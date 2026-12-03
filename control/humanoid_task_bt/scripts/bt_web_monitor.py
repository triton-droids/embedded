#!/usr/bin/env python3
"""BT.CPP v4 live monitor + tree/node workbench for humanoid_task_bt.

Pure stdlib HTTP (ThreadingHTTPServer) + rclpy, no external dependencies.

Scope is strictly the task layer:
  * read-only view of /task_bt/tree_snapshot (and /task_bt/state fallback);
  * XML read / validate / write of the configured ``tree_xml`` file only;
  * hot reload through the /task_bt/reload_tree Trigger service, which itself
    re-validates the tree (temporary BT::Tree + SafetyBodyGuard invariants).
It never publishes motor or velocity commands and never touches /safety/estop.

HTTP runs in its own threads and never blocks on ROS callbacks; ROS callbacks
only swap the latest snapshot under a lock.
"""
import argparse
import json
import os
import shutil
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

MAX_XML_BYTES = 512 * 1024
MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024
SNAPSHOT_STALE_S = 1.0

STATIC_FILES = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/index.html': ('index.html', 'text/html; charset=utf-8'),
    '/app.js': ('app.js', 'application/javascript; charset=utf-8'),
    '/styles.css': ('styles.css', 'text/css; charset=utf-8'),
}


# --------------------------------------------------------------------------- #
# Snapshot cache
# --------------------------------------------------------------------------- #
class SnapshotStore:
    """Thread-safe latest-value cache for tree snapshot + state JSON."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._snapshot = None
        self._snapshot_rx = None
        self._state = None
        self._state_rx = None
        self._seq = 0

    def update_snapshot(self, raw):
        if not isinstance(raw, str) or len(raw) > MAX_SNAPSHOT_BYTES:
            return False
        try:
            data = json.loads(raw, parse_constant=lambda _c: None)  # NaN/Infinity -> null
        except ValueError:
            return False
        if not isinstance(data, dict) or not isinstance(data.get('nodes'), list):
            return False
        with self._lock:
            self._snapshot = data
            self._snapshot_rx = self._clock()
            self._seq += 1
        return True

    def update_state(self, raw):
        if not isinstance(raw, str) or len(raw) > MAX_SNAPSHOT_BYTES:
            return False
        try:
            data = json.loads(raw, parse_constant=lambda _c: None)
        except ValueError:
            return False
        if not isinstance(data, dict):
            return False
        with self._lock:
            self._state = data
            self._state_rx = self._clock()
        return True

    def payload(self):
        now = self._clock()
        with self._lock:
            snap_age = None if self._snapshot_rx is None else now - self._snapshot_rx
            state_age = None if self._state_rx is None else now - self._state_rx
            return {
                'connected': snap_age is not None and snap_age <= SNAPSHOT_STALE_S,
                'state_connected': state_age is not None and state_age <= SNAPSHOT_STALE_S,
                'snapshot_age_s': snap_age,
                'state_age_s': state_age,
                'seq': self._seq,
                'server_time': time.time(),
                'snapshot': self._snapshot,
                'state': self._state,
            }


# --------------------------------------------------------------------------- #
# XML validation (structure only; C++ side re-validates against the factory)
# --------------------------------------------------------------------------- #
def _elements(node):
    return [c for c in node if isinstance(c.tag, str)]


def validate_tree_xml(text):
    """Return (ok, message). Cheap structural pre-check before touching disk."""
    if not isinstance(text, str) or not text.strip():
        return False, 'empty XML'
    if len(text.encode('utf-8')) > MAX_XML_BYTES:
        return False, f'XML larger than {MAX_XML_BYTES} bytes'
    upper = text.upper()
    if '<!DOCTYPE' in upper or '<!ENTITY' in upper:
        return False, 'DOCTYPE/ENTITY declarations are not allowed'
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        return False, f'XML parse error: {exc}'
    if root.tag != 'root':
        return False, f'top-level element must be <root>, got <{root.tag}>'
    if root.get('BTCPP_format') != '4':
        return False, 'root must declare BTCPP_format="4"'
    trees = root.findall('BehaviorTree')
    if not trees:
        return False, 'no <BehaviorTree> element found'
    ids = []
    for t in trees:
        tid = t.get('ID')
        if not tid:
            return False, '<BehaviorTree> without ID'
        if tid in ids:
            return False, f'duplicate BehaviorTree ID "{tid}"'
        ids.append(tid)
        if len(_elements(t)) != 1:
            return False, f'BehaviorTree "{tid}" must have exactly one root node'
    main_id = root.get('main_tree_to_execute') or (ids[0] if len(ids) == 1 else None)
    if main_id is None:
        return False, 'multiple trees require main_tree_to_execute'
    if main_id not in ids:
        return False, f'main_tree_to_execute "{main_id}" not found'
    main = trees[ids.index(main_id)]
    ok, msg = check_safety_guard(_elements(main)[0])
    if not ok:
        return False, msg
    return True, f'structure OK ({len(ids)} tree(s), main="{main_id}")'


def check_safety_guard(top):
    """Mirror of SoccerBehaviorTree::checkSafetyInvariants (fail fast in the UI)."""
    if top.tag != 'ReactiveFallback':
        return False, f'safety invariant: main tree root must be ReactiveFallback, got {top.tag}'
    kids = _elements(top)
    if not kids:
        return False, 'safety invariant: root ReactiveFallback has no children'
    guard = kids[0]
    if guard.tag != 'ReactiveSequence' or guard.get('name') != 'SafetyBodyGuard':
        return False, ('safety invariant: first child must be '
                       'ReactiveSequence name="SafetyBodyGuard"')
    gk = _elements(guard)
    if [g.tag for g in gk] != ['IsBodyNotControllable', 'HaltAndClearMemory']:
        return False, ('safety invariant: SafetyBodyGuard must be exactly '
                       'IsBodyNotControllable then HaltAndClearMemory')
    if gk[0].get('estop') != '{estop}' or gk[0].get('robot_mode') != '{robot_mode}':
        return False, ('safety invariant: IsBodyNotControllable must bind '
                       'estop="{estop}" robot_mode="{robot_mode}"')
    return True, 'ok'


# --------------------------------------------------------------------------- #
# Tree file access (single configured path only)
# --------------------------------------------------------------------------- #
class TreeFile:
    """Reads/writes exactly one configured XML path, confined to config_dir."""

    def __init__(self, tree_xml_path, config_dir=None):
        self.path = Path(os.path.abspath(os.path.expanduser(str(tree_xml_path))))
        base = config_dir if config_dir else self.path.parent
        self.config_dir = Path(os.path.abspath(os.path.expanduser(str(base))))
        self._lock = threading.Lock()

    def check_allowed(self):
        if self.path.suffix.lower() != '.xml':
            return False, f'tree_xml must be an .xml file: {self.path}'
        try:
            self.path.relative_to(self.config_dir)
        except ValueError:
            return False, f'tree_xml {self.path} is outside config dir {self.config_dir}'
        # With --symlink-install the share file links to the source file; the
        # link target (what actually gets written) must also be an .xml file.
        if Path(os.path.realpath(self.path)).suffix.lower() != '.xml':
            return False, 'tree_xml resolves to a non-.xml file'
        return True, 'ok'

    def read(self):
        return self.path.read_text(encoding='utf-8')

    def write_with_backup(self, text):
        """Atomic replace of the real file; returns backup path (or None)."""
        ok, msg = self.check_allowed()
        if not ok:
            raise PermissionError(msg)
        with self._lock:
            real = Path(os.path.realpath(self.path))
            backup = None
            if real.exists():
                backup = real.with_name(real.name + '.bak')
                shutil.copy2(real, backup)
            fd, tmp = tempfile.mkstemp(prefix='.' + real.name + '.', dir=str(real.parent))
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    f.write(text)
                    f.flush()
                    os.fsync(f.fileno())
                if real.exists():
                    shutil.copymode(real, tmp)
                os.replace(tmp, real)
            except BaseException:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
            return backup

    def restore(self, backup):
        if backup is None:
            return
        with self._lock:
            real = Path(os.path.realpath(self.path))
            shutil.copy2(backup, real)


# --------------------------------------------------------------------------- #
# HTTP layer
# --------------------------------------------------------------------------- #
def make_handler(store, tree_file, web_root, reload_fn, allow_apply=True, override_fn=None):
    web_root = Path(web_root)

    class Handler(BaseHTTPRequestHandler):
        server_version = 'bt_web_monitor/1.0'
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):  # keep ROS console quiet
            pass

        # ---- helpers -------------------------------------------------------
        def _send(self, code, body, ctype):
            data = body if isinstance(body, bytes) else body.encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, allow_nan=False, default=str),
                       'application/json; charset=utf-8')

        def _same_origin(self):
            origin = self.headers.get('Origin')
            if not origin:
                return True
            return urlsplit(origin).netloc == self.headers.get('Host', '')

        def _read_json_body(self):
            ctype = self.headers.get('Content-Type', '').split(';')[0].strip().lower()
            if ctype != 'application/json':
                return None, 'Content-Type must be application/json'
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                return None, 'bad Content-Length'
            if length <= 0 or length > MAX_XML_BYTES * 2:
                return None, 'request body empty or too large'
            try:
                return json.loads(self.rfile.read(length).decode('utf-8')), None
            except (ValueError, UnicodeDecodeError):
                return None, 'body is not valid JSON'

        # ---- GET -----------------------------------------------------------
        def do_GET(self):
            path = urlsplit(self.path).path
            if path in STATIC_FILES:
                name, ctype = STATIC_FILES[path]
                try:
                    self._send(200, (web_root / name).read_bytes(), ctype)
                except OSError:
                    self._send(404, 'missing web asset', 'text/plain')
                return
            if path == '/api/snapshot':
                self._json(200, store.payload())
                return
            if path == '/api/xml':
                try:
                    self._json(200, {'ok': True, 'path': str(tree_file.path),
                                     'xml': tree_file.read(),
                                     'writable': allow_apply and tree_file.check_allowed()[0]})
                except OSError as exc:
                    self._json(404, {'ok': False, 'path': str(tree_file.path),
                                     'message': f'cannot read tree_xml: {exc}'})
                return
            self._json(404, {'ok': False, 'message': 'not found'})

        # ---- POST ----------------------------------------------------------
        def do_POST(self):
            path = urlsplit(self.path).path
            if not self._same_origin():
                self._json(403, {'ok': False, 'message': 'cross-origin request rejected'})
                return
            if path == '/api/tree/reload':
                ok, msg = reload_fn()
                self._json(200 if ok else 502, {'ok': ok, 'message': msg})
                return
            if path == '/api/test/override':
                if override_fn is None:
                    self._json(403, {'ok': False, 'message': 'test override not configured'})
                    return
                body, err = self._read_json_body()
                if err or not isinstance(body, dict):
                    self._json(400, {'ok': False, 'message': err or 'body must be a JSON object'})
                    return
                ok, msg = override_fn(body)
                self._json(200 if ok else 400, {'ok': ok, 'message': msg})
                return
            if path not in ('/api/tree/apply', '/api/tree/validate'):
                self._json(404, {'ok': False, 'message': 'not found'})
                return
            body, err = self._read_json_body()
            if err:
                self._json(400, {'ok': False, 'message': err})
                return
            xml_text = body.get('xml') if isinstance(body, dict) else None
            ok, msg = validate_tree_xml(xml_text)
            if not ok:
                self._json(400, {'ok': False, 'message': msg})
                return
            if path == '/api/tree/validate':
                self._json(200, {'ok': True, 'message': msg})
                return
            if not allow_apply:
                self._json(403, {'ok': False, 'message': 'apply disabled (allow_apply=false)'})
                return
            allowed, why = tree_file.check_allowed()
            if not allowed:
                self._json(403, {'ok': False, 'message': why})
                return
            try:
                backup = tree_file.write_with_backup(xml_text)
            except OSError as exc:
                self._json(500, {'ok': False, 'message': f'write failed: {exc}'})
                return
            r_ok, r_msg = reload_fn()
            if not r_ok:
                # Keep disk consistent with the still-active tree.
                try:
                    tree_file.restore(backup)
                    restored = ' (file restored from .bak)'
                except OSError as exc:
                    restored = f' (RESTORE FAILED: {exc})'
                self._json(502, {'ok': False, 'message': f'reload rejected: {r_msg}{restored}'})
                return
            self._json(200, {'ok': True, 'message': r_msg,
                             'backup': str(backup) if backup else None,
                             'path': str(tree_file.path)})

    return Handler


def make_server(host, port, store, tree_file, web_root, reload_fn, allow_apply=True, override_fn=None):
    handler = make_handler(store, tree_file, web_root, reload_fn, allow_apply, override_fn)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


# --------------------------------------------------------------------------- #
# ROS 2 node
# --------------------------------------------------------------------------- #
def _default_share():
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory('humanoid_task_bt'))
    except Exception:  # noqa: BLE001 - running from source tree
        return Path(__file__).resolve().parent.parent


def main(argv=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
    from rclpy.node import Node
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    cli, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    share = _default_share()

    class BtWebMonitor(Node):
        def __init__(self):
            super().__init__('bt_web_monitor')
            self.declare_parameter('host', '127.0.0.1')
            self.declare_parameter('port', 8082)
            self.declare_parameter('tree_xml', str(share / 'config' / 'soccer_bt.xml'))
            self.declare_parameter('config_dir', '')
            self.declare_parameter('web_root', str(share / 'web_ui'))
            self.declare_parameter('snapshot_topic', '/task_bt/tree_snapshot')
            self.declare_parameter('state_topic', '/task_bt/state')
            self.declare_parameter('reload_service', '/task_bt/reload_tree')
            self.declare_parameter('test_override_topic', '/task_bt/test_override')
            self.declare_parameter('reload_timeout_s', 3.0)
            self.declare_parameter('allow_apply', True)
            self.store = SnapshotStore()
            self.create_subscription(
                String, self.get_parameter('snapshot_topic').value,
                lambda m: self.store.update_snapshot(m.data), 2)
            self.create_subscription(
                String, self.get_parameter('state_topic').value,
                lambda m: self.store.update_state(m.data), 2)
            self.reload_client = self.create_client(
                Trigger, self.get_parameter('reload_service').value)
            self.override_pub = self.create_publisher(
                String, self.get_parameter('test_override_topic').value, 5)

        def publish_override(self, payload):
            snap = self.store.payload().get('snapshot') or {}
            topics = snap.get('topics') or {}
            if topics and not topics.get('allow_test_override', False):
                return False, 'allow_test_override is false on task_bt_node (set use_sim_time:=false or allow_test_override:=true)'
            self.override_pub.publish(String(data=json.dumps(payload, allow_nan=False)))
            return True, ('override applied' if payload.get('active') else 'override cleared')

        def call_reload(self):
            timeout = float(self.get_parameter('reload_timeout_s').value)
            if not self.reload_client.wait_for_service(timeout_sec=min(1.0, timeout)):
                return False, 'reload service /task_bt/reload_tree not available'
            done = threading.Event()
            fut = self.reload_client.call_async(Trigger.Request())
            fut.add_done_callback(lambda _f: done.set())
            if not done.wait(timeout):
                fut.cancel()
                return False, f'reload service timed out after {timeout:.1f}s'
            res = fut.result()
            if res is None:
                return False, 'reload service returned no result'
            return bool(res.success), res.message

    node = BtWebMonitor()
    host = cli.host or node.get_parameter('host').value
    port = cli.port or int(node.get_parameter('port').value)
    tree_file = TreeFile(node.get_parameter('tree_xml').value,
                         node.get_parameter('config_dir').value or None)
    server = make_server(host, port, node.store, tree_file,
                         node.get_parameter('web_root').value, node.call_reload,
                         bool(node.get_parameter('allow_apply').value),
                         node.publish_override)
    threading.Thread(target=server.serve_forever, name='bt_web_http', daemon=True).start()
    node.get_logger().info(
        f'BT workbench on http://{host}:{port}/ (tree_xml={tree_file.path}, '
        f'apply={"on" if node.get_parameter("allow_apply").value else "off"})')

    # The reload call waits on its future from the HTTP thread, so one executor
    # thread is enough. EventsExecutor: rclpy's SingleThreaded/MultiThreaded
    # executors cost ~1 ms of CPU per callback on the Jetson (evaluation/bt_jetson
    # round 7). HUMANOID_ROS_EXECUTOR=single restores MultiThreadedExecutor(2).
    executor = None
    if os.environ.get('HUMANOID_ROS_EXECUTOR', 'events') != 'single':
        try:
            from rclpy.experimental import EventsExecutor
            executor = EventsExecutor()
        except ImportError:
            pass
    if executor is None:
        executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        server.shutdown()
        server.server_close()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
