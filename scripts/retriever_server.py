"""Serve the dense index over HTTP so that it is loaded once for the whole job.

python scripts/retriever_server.py --data-dir data_wiki18 --port 8100
  GET  /health            -> {"ntotal": ..., "stats": "..."}
  POST /search {"query": "...", "n": 20}   -> {"ids": [passage ids, best first]}
Requests arriving together are answered from one batched scan of the index.
"""
import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("RETRIEVER_THREADS", 0)))
    a = ap.parse_args()
    with open(os.path.join(a.data_dir, "corpus.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    import faiss
    from kbgap.corpus import JsonlCorpus
    from kbgap.dense import DenseSearch, HashEncoder
    if a.threads:
        faiss.omp_set_num_threads(a.threads)
    print(f"[retriever] faiss threads: {faiss.omp_get_max_threads()}", flush=True)
    corpus = JsonlCorpus(cfg["corpus"])
    engine = DenseSearch(corpus, index_path=cfg["index"], model=cfg.get("model", "intfloat/e5-base-v2"),
                         device=os.environ.get("RETRIEVER_DEVICE", "cpu"),
                         encoder=HashEncoder() if cfg.get("encoder") == "hash" else None)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"ntotal": int(engine.index.ntotal), "stats": engine.stats()})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self._send({"ids": engine.top_ids(req["query"], int(req.get("n", 10)))})
            except Exception as e:
                self._send({"error": f"{type(e).__name__}: {e}"}, 500)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    srv.daemon_threads = True
    print(f"[retriever] serving on :{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
