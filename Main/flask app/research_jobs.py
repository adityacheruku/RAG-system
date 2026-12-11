"""Bounded, process-local research jobs. No persistence or public tenancy."""
import secrets
import threading
import time

from flask import jsonify, request


TERMINAL = {'completed', 'cancelled', 'failed'}


def register_research(app, admit, release, valid_query, make_engine, available):
    jobs = {}
    lock = threading.Lock()
    ttl = 600
    cap = 12

    def remove(jid):
        job = jobs.pop(jid, None)
        if job and job.get('expiry_timer') is not None:
            job['expiry_timer'].cancel()

    def expire(jid):
        with lock:
            remove(jid)

    def cleanup(now):
        for jid in list(jobs):
            job = jobs[jid]
            if job['status'] in TERMINAL and now - job['updated'] > ttl:
                remove(jid)

    @app.after_request
    def never_cache_research(response):
        if request.path.startswith('/research/'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.before_request
    def local_research_only():
        if request.path.startswith('/research/'):
            # Local process boundary, not authentication. Refuse unexpected
            # host/origin values (including DNS-rebinding browser requests).
            if request.host not in ('127.0.0.1', 'localhost', '127.0.0.1:5004',
                                    '127.0.0.1:5014', 'localhost:5004', 'localhost:5014'):
                return jsonify({'error': 'Local access only'}), 403
            if request.headers.get('Origin') not in (None, 'http://' + request.host):
                return jsonify({'error': 'Local access only'}), 403

    def snapshot(jid, job):
        result = {k: job[k] for k in ('status', 'stage', 'progress')}
        result['job_id'] = jid
        result['progress'] = list(job['progress'])
        if 'result' in job:
            result['result'] = job['result']
        if 'error' in job:
            result['error'] = job['error']
        return result

    @app.post('/research/jobs')
    def create_research_job():
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not valid_query(data.get('query')) or data.get('mode') not in ('quick', 'deep'):
            return jsonify({'error': 'Invalid query or mode'}), 400
        if not available():
            return jsonify({'error': 'Research providers are not configured or enabled'}), 503
        text, mode = data['query'].strip(), data['mode']
        with lock:
            cleanup(time.monotonic())
            evict = None
            if len(jobs) >= cap:
                # Evict only completed/failed/cancelled jobs, oldest first.
                finished = [jid for jid, j in jobs.items() if j['status'] in TERMINAL]
                if not finished:
                    return jsonify({'error': 'Research capacity exhausted'}), 503
                evict = min(finished, key=lambda jid: jobs[jid]['updated'])
            rejected = admit()
            if rejected:
                answer, code = rejected
                return jsonify({'error': answer}), code
            if evict:
                remove(evict)
            jid = secrets.token_urlsafe(24)
            event = threading.Event()
            job = {'status': 'queued', 'stage': 'queued', 'progress': [], 'updated': time.monotonic(), 'cancel': event}
            jobs[jid] = job

        def report(stage, **counts):
            with lock:
                if event.is_set():
                    return
                job['stage'] = stage
                job['progress'].append({'stage': stage, **counts})
                job['progress'] = job['progress'][-40:]
                job['updated'] = time.monotonic()

        def worker():
            try:
                with lock:
                    if event.is_set():
                        job['status'] = 'cancelled'
                        job['stage'] = 'cancelled'
                        return
                    job['status'] = 'running'
                engine = make_engine()
                result = engine.run(text, mode, event, report, time.monotonic() + (45 if mode == 'quick' else 90))
                with lock:
                    if event.is_set():
                        job['status'] = 'cancelled'
                        job['stage'] = 'cancelled'
                    else:
                        job['status'] = 'completed'
                        job['stage'] = 'completed'
                        job['result'] = result
            except Exception:
                with lock:
                    job['status'] = 'cancelled' if event.is_set() else 'failed'
                    job['stage'] = job['status']
                    if not event.is_set():
                        job['error'] = 'Research could not complete within its available resources. Try again later.'
            finally:
                try:
                    with lock:
                        job['updated'] = time.monotonic()
                        if jobs.get(jid) is job:
                            timer = threading.Timer(ttl, expire, args=(jid,))
                            timer.daemon = True
                            job['expiry_timer'] = timer
                            try:
                                timer.start()
                            except RuntimeError:
                                # Access-time expiry still applies if the
                                # process cannot create the expiry worker.
                                pass
                finally:
                    release()

        try:
            threading.Thread(target=worker, daemon=True).start()
        except Exception:
            with lock:
                jobs.pop(jid, None)
            release()
            return jsonify({'error': 'Research unavailable'}), 503
        return jsonify({'job_id': jid, 'status': 'queued'}), 202

    @app.get('/research/jobs/<jid>')
    def get_research_job(jid):
        with lock:
            cleanup(time.monotonic())
            job = jobs.get(jid)
            if job is None:
                return jsonify({'error': 'Research job unavailable'}), 404
            return jsonify(snapshot(jid, job))

    @app.post('/research/jobs/<jid>/cancel')
    def cancel_research_job(jid):
        with lock:
            cleanup(time.monotonic())
            job = jobs.get(jid)
            if job is None:
                return jsonify({'error': 'Research job unavailable'}), 404
            if job['status'] not in TERMINAL:
                job['cancel'].set()
                job['stage'] = 'cancel_requested'
            return jsonify(snapshot(jid, job))

    @app.delete('/research/jobs/<jid>')
    def discard_research_job(jid):
        with lock:
            cleanup(time.monotonic())
            job = jobs.get(jid)
            if job is None:
                return jsonify({'error': 'Research job unavailable'}), 404
            if job['status'] not in TERMINAL:
                return jsonify({'error': 'Cancel active research first'}), 409
            remove(jid)
            return jsonify({'status': 'discarded'})
