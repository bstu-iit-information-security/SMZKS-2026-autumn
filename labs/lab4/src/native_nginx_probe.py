"""Actual local Nginx static-server probe. No commands in query are executed."""
import tempfile, subprocess, socket, time, urllib.request, pathlib, shutil, xml.etree.ElementTree as ET
ROOT = pathlib.Path(__file__).resolve().parents[1]
SIG = ET.parse(ROOT/'config/local_rules.xml').findtext('rule/match')

def main():
    nginx = shutil.which('nginx')
    if not nginx: raise SystemExit('Nginx unavailable: native probe not performed')
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp); log = p/'access.log'
        cfg = p/'nginx.conf'
        cfg.write_text(f'''pid {p}/nginx.pid;
error_log {p}/error.log;
worker_processes 1;
events {{ worker_connections 128; }}
http {{ access_log {log} combined;
server {{ listen 127.0.0.1:{port}; location / {{ default_type text/plain; return 200 "Lab4 static endpoint"; }} }} }}
''')
        proc = subprocess.Popen([nginx, '-p', tmp, '-c', str(cfg), '-g', 'daemon off;'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            time.sleep(.5)
            if proc.poll() is not None: raise RuntimeError(proc.stderr.read().decode())
            print('Actual local Nginx:', subprocess.check_output([nginx,'-v'],stderr=subprocess.STDOUT,text=True).strip())
            paths = ['/', '/?q=hello', '/?x=%3Cimg%20src=x%20onerror=alert(1)%3E', '/?cmd=1']
            for path in paths:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}'+path,timeout=5) as r:
                    assert r.read() == b'Lab4 static endpoint'
                    print(f'HTTP {r.status} {path}')
            time.sleep(.2)
            lines = log.read_text().splitlines(); assert len(lines)==len(paths)
            matches = [SIG in line for line in lines]
            assert matches == [False,False,True,False], matches
            (ROOT/'evidence/native_access.log').write_text('\n'.join(lines)+'\n')
            for line, match in zip(lines,matches): print(('MATCH    ' if match else 'NO MATCH ')+line)
            print('PASS: 4 real HTTP requests; 1 exact signature match; 3 negative controls.')
            print('This is a local literal-match test, NOT wazuh-logtest or a Wazuh alert.')
        finally:
            proc.terminate(); proc.wait(timeout=5)
if __name__=='__main__': main()
