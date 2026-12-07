"""Install the audited GUI-only route into each fresh guest, preserving its base.

Legacy /execute is used solely for controlled bootstrap before admitting a guest.
Model-generated GUI actions never use this path or replay a failed submission.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path
import time

import requests

MARKER = "# SCALECUA_GUI_CONTRACT_V1_BEGIN"
NAMES = {"_cleanup_gui_process", "execute_gui_command"}
HERE = Path(__file__).resolve().parent
CANONICAL = HERE.parents[1] / "server/main.py"
MANIFEST = HERE / "gui_guest_installation.json"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def gui_units(canonical):
    text = canonical.decode("utf-8")
    lines = text.splitlines(keepends=True)
    found = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    if {n.name for n in found} != NAMES or len(found) != 2:
        raise ValueError("canonical GUI function set is not exact")
    return "\n\n".join("".join(lines[min([n.lineno] + [d.lineno for d in n.decorator_list])-1:n.end_lineno])
                       for n in found).encode("utf-8")


def materialize(before, canonical):
    text = before.decode("utf-8")
    if MARKER in text or "/execute/gui" in text:
        raise ValueError("unrecognized existing GUI overlay; never overwrite it")
    tree = ast.parse(text)
    if any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in NAMES | {"scalecua_gui_capabilities"} for n in tree.body):
        raise ValueError("guest GUI function name collision")
    mains = [n for n in tree.body if isinstance(n, ast.If) and
             isinstance(n.test, ast.Compare) and ast.unparse(n.test) == "__name__ == '__main__'"]
    if len(mains) != 1:
        raise ValueError("guest main guard must be unique")
    units = gui_units(canonical)
    block = ("\n" + MARKER + "\nimport math\nimport signal\n"
             + f"_SCALECUA_GUI_CANONICAL_SHA = {_sha(canonical)!r}\n"
             + f"_SCALECUA_GUI_UNITS_SHA = {_sha(units)!r}\n"
             + units.decode("utf-8") + "\n\n"
             + "@app.route('/execute/gui/capabilities', methods=['GET'])\n"
             + "def scalecua_gui_capabilities():\n"
             + "    import hashlib, os\n"
             + "    with open(__file__, 'rb') as stream:\n"
             + "        installed = hashlib.sha256(stream.read()).hexdigest()\n"
             + "    return jsonify({'gui_action_contract': 1, 'pid': os.getpid(),\n"
             + "        'canonical_gui_source_sha256': _SCALECUA_GUI_CANONICAL_SHA,\n"
             + "        'gui_units_sha256': _SCALECUA_GUI_UNITS_SHA,\n"
             + "        'guest_main_sha256': installed})\n"
             + "# SCALECUA_GUI_CONTRACT_V1_END\n\n")
    lines = text.splitlines(keepends=True)
    index = mains[0].lineno - 1
    after = ("".join(lines[:index]) + block + "".join(lines[index:])).encode("utf-8")
    ast.parse(after)
    return after


def bootstrap_read_main(base_url):
    code = "import base64;print(base64.b64encode(open('/home/user/server/main.py','rb').read()).decode())"
    response = requests.post(base_url + "/execute", json={"command": ["python3", "-c", code], "shell": False},
                             timeout=(5, 30), allow_redirects=False)
    response.raise_for_status()
    value = response.json()
    if type(value.get("returncode")) is not int or value["returncode"] != 0:
        raise RuntimeError("cannot read bootstrap guest main")
    raw = base64.b64decode(value["output"].strip(), validate=True)
    if len(raw) > 1 << 20:
        raise ValueError("guest source exceeds bootstrap bound")
    return raw


def install_gui_contract(base_url, *, manifest_path=MANIFEST, canonical_path=CANONICAL):
    manifest = json.loads(Path(manifest_path).read_text())
    canonical = Path(canonical_path).read_bytes()
    if _sha(canonical) != manifest["canonical_gui_source_sha256"]:
        raise RuntimeError("canonical GUI source differs from installed deployment manifest")
    if _sha(gui_units(canonical)) != manifest["gui_units_sha256"]:
        raise RuntimeError("GUI executable units differ from installed deployment manifest")
    before = bootstrap_read_main(base_url)
    actual = _sha(before)
    changed = actual != manifest["expected_after_sha256"]
    if changed:
        if actual not in manifest["allowed_before_sha256"]:
            raise RuntimeError("unknown guest main before GUI bootstrap; refuse overwrite")
        after = materialize(before, canonical)
        if _sha(after) != manifest["expected_after_sha256"]:
            raise RuntimeError("materialized GUI guest differs from approved composition")
        # The one write is guarded inside the guest too. No write replay after
        # disconnect/reloader ambiguity: only capability observations follow.
        script = ("import base64,hashlib,pathlib,os\n"
                  "p=pathlib.Path('/home/user/server/main.py')\n"
                  + f"assert hashlib.sha256(p.read_bytes()).hexdigest()=={actual!r}\n"
                  + f"raw=base64.b64decode({base64.b64encode(after).decode()!r})\n"
                  + f"assert hashlib.sha256(raw).hexdigest()=={manifest['expected_after_sha256']!r}\n"
                  + "t=p.with_name('main.py.gui-install.tmp');assert not t.exists()\n"
                  + "t.write_bytes(raw);t.chmod(p.stat().st_mode & 0o777);os.replace(t,p)\n"
                  + "print('GUI_BOOTSTRAP_WRITTEN')\n")
        try:
            response = requests.post(base_url + "/execute", json={"command": ["python3", "-c", script], "shell": False},
                                     timeout=(5, 30), allow_redirects=False)
            if response.status_code == 200:
                data = response.json()
                if type(data.get("returncode")) is not int or data["returncode"] != 0:
                    raise RuntimeError("guarded guest GUI write failed")
            elif response.status_code not in (500, 502, 503, 504):
                raise RuntimeError(f"guest bootstrap rejected: HTTP {response.status_code}")
        except requests.RequestException:
            pass  # Possibly written/reloading. Confirm through read-only GET, never replay.
    deadline = time.monotonic() + 45
    last_error = "capability not observed"
    while time.monotonic() < deadline:
        try:
            response = requests.get(base_url + "/execute/gui/capabilities", timeout=(3, 5), allow_redirects=False)
            response.raise_for_status()
            value = response.json()
            if (type(value.get("gui_action_contract")) is int and value["gui_action_contract"] == 1
                    and value.get("canonical_gui_source_sha256") == manifest["canonical_gui_source_sha256"]
                    and value.get("gui_units_sha256") == manifest["gui_units_sha256"]
                    and value.get("guest_main_sha256") == manifest["expected_after_sha256"]
                    and type(value.get("pid")) is int and value["pid"] > 0):
                return {"changed": changed, "before_sha256": actual, **value}
            last_error = "guest in-memory release/canonical/installed identity mismatch"
        except (requests.RequestException, ValueError) as exc:
            last_error = type(exc).__name__
        time.sleep(1)
    raise RuntimeError("GUI guest installation did not become live: " + last_error)
