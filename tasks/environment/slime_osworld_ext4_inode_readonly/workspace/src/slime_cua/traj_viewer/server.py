"""Dependency-free trajectory viewer server (stdlib only). Binds 0.0.0.0.
Endpoints:
  GET /                      -> frontend (frontend/index.html)
  GET /api/manifest          -> {models, tasks[]}
  GET /api/traj?model=&task_id=&run=  -> {steps:[{idx,thought,action,has_image,image_url,reward}], ...}
  GET /img/<model>/<task_id>/<step>   -> JPEG (A/B only), disk-cached
"""
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote
import traj_data

HERE=os.path.dirname(os.path.abspath(__file__))
FRONTEND=os.path.join(HERE,"frontend")
PORT=int(os.environ.get("PORT","8080"))

class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def _send(self,code,body,ctype="application/json",cache=False):
        self.send_response(code)
        self.send_header("Content-Type",ctype)
        self.send_header("Content-Length",str(len(body)))
        if cache: self.send_header("Cache-Control","public, max-age=86400")
        self.end_headers()
        self.wfile.write(body)
    def _json(self,obj,code=200):
        self._send(code,json.dumps(obj).encode())
    def do_GET(self):
        u=urlparse(self.path); path=unquote(u.path); q=parse_qs(u.query)
        try:
            if path=="/" or path=="/index.html":
                f=os.path.join(FRONTEND,"index.html")
                if os.path.isfile(f):
                    self._send(200,open(f,"rb").read(),"text/html; charset=utf-8")
                else:
                    self._send(200,b"<h1>frontend/index.html not built yet</h1>","text/html")
            elif path=="/api/manifest":
                self._json({"models":traj_data.models(),"tasks":traj_data.manifest_tasks()})
            elif path=="/api/traj":
                model=q.get("model",[""])[0]; tid=q.get("task_id",[""])[0]; run=q.get("run",[None])[0]
                tr=traj_data.get_traj(model,tid,run)
                if tr is None: self._json({"error":"not found"},404)
                else: self._json(tr)
            elif path.startswith("/img/"):
                parts=path[len("/img/"):].split("/")
                if len(parts)>=3:
                    model=parts[0]; step=int(parts[-1]); tid="/".join(parts[1:-1])
                    im=traj_data.get_image(model,tid,step)
                    if im: self._send(200,im[0],im[1],cache=True)
                    else: self._send(404,b"no image","text/plain")
                else: self._send(400,b"bad img path","text/plain")
            elif path.startswith("/static/"):
                f=os.path.join(FRONTEND,path[len("/static/"):])
                if os.path.isfile(f):
                    ext=f.rsplit(".",1)[-1]
                    ct={"css":"text/css","js":"application/javascript"}.get(ext,"text/plain")
                    self._send(200,open(f,"rb").read(),ct,cache=True)
                else: self._send(404,b"not found","text/plain")
            else:
                self._send(404,b"not found","text/plain")
        except Exception as e:
            self._json({"error":str(e)},500)

if __name__=="__main__":
    os.makedirs(FRONTEND,exist_ok=True)
    srv=ThreadingHTTPServer(("0.0.0.0",PORT),H)
    print(f"Trajectory viewer serving on http://0.0.0.0:{PORT}",flush=True)
    srv.serve_forever()
