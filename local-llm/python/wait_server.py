import time, urllib.request
for _ in range(180):
    try:
        with urllib.request.urlopen('http://127.0.0.1:8084/health',timeout=2) as r:
            if r.status==200: break
    except OSError: pass
    time.sleep(2)
else: raise SystemExit('health check timeout (360s)')
