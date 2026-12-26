"""Linux sandbox for a single solution. Expected values stay in the controller."""
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys


def main():
    # Reuse the audited Landlock/seccomp boundary. Fail closed on unsupported systems.
    module = Path(__file__).resolve().parents[1] / "research/otb/worker.py"
    spec = importlib.util.spec_from_file_location("policy", module)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    work = Path.cwd()
    resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
    resource.setrlimit(resource.RLIMIT_FSIZE, (131072, 131072))
    resource.setrlimit(resource.RLIMIT_AS, (384 << 20, 384 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    requests = json.load(sys.stdin)
    policy.isolate_files(work, work)
    policy.isolate_syscalls()
    # The parent distinguishes policy setup errors from incorrect submissions.
    print("sandbox-ready", flush=True)
    if isinstance(requests, dict):
        # Open product briefs supply their own smoke tests, never used as a score.
        import ast
        tests = ast.parse(requests["tests"])
        if not any(isinstance(node, ast.Assert) for node in ast.walk(tests)):
            raise ValueError("provide executable assertions")
        sys.path.insert(0, str(work))
        import solution
        exec(compile(tests, "checks.py", "exec"), {"__name__": "__main__", "solution": solution})
        print("checks-finished")
        return
    env = {"__name__": "solution"}
    code = (work / "solution.py").read_text(encoding="utf8")
    exec(compile(code, "solution.py", "exec"), env)
    print(json.dumps([env["solve"](x) for x in requests], allow_nan=False))


if __name__ == "__main__":
    main()
