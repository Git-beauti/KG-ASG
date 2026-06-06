import argparse
import json
import logging
import sys

from expert_model import CollisionExpertRunner


logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--prompt_path", required=True)
    parser.add_argument("--scene_prompt_path", required=True)
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    runner = CollisionExpertRunner(
        model_dir=args.model_dir,
        prompt_path=args.prompt_path,
        scene_prompt_path=args.scene_prompt_path,
        device_map=args.device_map,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    LOGGER.info("External Collision Expert worker started with %s", sys.executable)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            op = str(request.get("op", "")).strip()
            if op == "ping":
                response = {"status": "ok", "message": "pong"}
            elif op == "shutdown":
                response = {"status": "ok", "message": "shutdown"}
                sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                break
            elif op == "evaluate_candidate":
                payload = runner.evaluate_candidate(request.get("scene_signature", {}) or {})
                response = {"status": "ok", "payload": payload}
            elif op == "evaluate_scene":
                payload = runner.evaluate_scene(request.get("scene_signature", {}) or {})
                response = {"status": "ok", "payload": payload}
            else:
                response = {"status": "error", "error": f"unknown op: {op}"}
        except Exception as exc:
            LOGGER.exception("External worker request failed")
            response = {"status": "error", "error": str(exc)}
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
