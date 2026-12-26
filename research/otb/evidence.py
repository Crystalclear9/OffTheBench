"""Evidence is issued by the broker. An artifact id names one immutable revision."""

import csv
import hashlib
import hmac
import io
import json
import math
import re
import time
import uuid

from .charts import chart, plot_keys

# The same names travel from experiment output to inline citations.
METRIC_NAME = r"[^\[\]\r\n]+"
INSERT = re.compile(rf"\[\[@?(r[0-9a-f]+):({METRIC_NAME})\]\]")
REFERENCE = re.compile(rf"\[@(r[0-9a-f]+):({METRIC_NAME})\]")
MEASUREMENT_PAGE_SIZE = 32


def metric_items(group, prefix=""):
    """Expose nested numerical groups under stable, citable dotted paths."""
    for name, value in group.items():
        if not name.strip() or not re.fullmatch(METRIC_NAME, name):
            raise ValueError(f"Use a single-line metric name without brackets for {name!r}.")
        path = prefix + name
        if isinstance(value, dict) and value:
            yield from metric_items(value, path + ".")
        else:
            yield path, value


class ExplorationLog(ValueError):
    """Plain stdout can describe exploration, but cannot reproduce a measurement."""


def read_result(stdout):
    """Decode the measurement format shared by publication and verification."""
    try:
        output = json.loads(stdout)
    except json.JSONDecodeError:
        if stdout.strip() and not stdout.lstrip().startswith(("{", "[")) and '"metrics"' not in stdout:
            raise ExplorationLog("Logs only. Call report to publish measurements.") from None
        raise ValueError('Call report({"estimate": value}) once. Use print for logs.') from None
    metrics = output.get("metrics") if isinstance(output, dict) else None
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError('Give the measurements to cite, e.g. report({"estimate": value}).')
    flat = {}
    for name, value in metric_items(metrics):
        if name in flat:
            raise ValueError(f"Duplicate metric path {name!r}")
        flat[name] = value
    # Only measured numbers can become claims. Preserve descriptive fields
    # separately so an accompanying state name never invalidates a fit.
    numbers, labels = {}, {}
    for name, value in flat.items():
        if type(value) is int or (type(value) is float and math.isfinite(value)):
            numbers[name] = value
        elif isinstance(value, (str, list, bool)):
            if isinstance(value, list):
                encode(value)  # Reject nested NaN or infinity before signing the receipt.
            labels[name] = value
        else:
            raise ValueError(f"Expected a finite measurement or label for metrics[{name!r}]")
    if not numbers:
        raise ValueError(f"Report at least one numeric measurement alongside {', '.join(labels)}")
    return dict(output, metrics=numbers, labels=labels)


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def reject_json_constant(token):
    raise ValueError(f"Invalid JSON constant {token}")


def export_info(content, kind):
    if content is None and kind is None:
        return None
    if isinstance(content, dict):
        if kind not in (None, "files") or not content:
            raise ValueError('Write named CSV, JSON or Parquet files to OTB_OUTPUT_DIR without a single-file format')
        files = {}
        for name, data in content.items():
            if not re.fullmatch(r"[\w.-]+\.(csv|json|parquet)", name):
                raise ValueError(f"Use a plain CSV, JSON or Parquet filename: {name}")
            files[name] = export_info(data, name.rsplit(".", 1)[1])
        return dict(format="files", files=files, size=sum(f["size"] for f in files.values()),
                    sha256=digest(encode(files)))
    if not content or kind not in ("csv", "json", "parquet"):
        raise ValueError("Write OTB_OUTPUT_FILE and declare csv, json or parquet")
    if kind == "json":
        json.loads(content, parse_constant=reject_json_constant)
    if kind == "csv":
        reader = csv.reader(io.StringIO(content.decode()))
        columns = next(reader, [])
        if not columns or any(len(row) != len(columns) for row in reader):
            raise ValueError("Invalid CSV shape")
    if kind == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        if not content.startswith(b"PAR1"):
            raise ValueError("Invalid parquet header")
        try:
            pq.read_metadata(pa.BufferReader(content))
        except (pa.ArrowException, OSError) as exc:
            raise ValueError(f"Invalid parquet metadata: {exc}") from exc
    return dict(
        format=kind, sha256=hashlib.sha256(content).hexdigest(), size=len(content)
    )


def export_matches(data, meta):
    if meta["format"] == "files":
        return all(export_matches(data[name], item) for name, item in meta["files"].items())
    return hashlib.sha256(data).hexdigest() == meta["sha256"]


def ledger_key(target_id, aspect, sample):
    if (
        not all(isinstance(v, str) for v in (target_id, aspect, sample))
        or not target_id.strip()
        or not aspect.strip()
    ):
        raise ValueError("Use text for target_id, aspect and slice")
    return target_id, aspect, sample


class Evidence:
    def __init__(self, run, key):
        self.run = run
        self.key = key
        self.nodes = {}
        self.receipts = {}
        self.ledger = {}

    def add_evidence(self, entries, source):
        """Merge verified measurements by target, aspect and sample, retaining prior excerpts."""
        for target, aspects in entries.items():
            bucket = self.ledger.setdefault(target, {})
            for aspect, items in aspects.items():
                rows = bucket.setdefault(aspect, [])
                index = {(r["receipt"], r["metric"], r["slice"]): r for r in rows}
                for item in items:
                    key = item["receipt"], item["metric"], item["slice"]
                    row = index.get(key)
                    if row is None:
                        row = index[key] = dict(
                            **item, sources=[], excerpts={}, stale=False
                        )
                        rows.append(row)
                    if source not in row["sources"]:
                        row["sources"].append(source)
                    if item["excerpt"]:
                        row["excerpts"][source] = item["excerpt"]
                        row["excerpt"] = item["excerpt"]
        save(self.run / "evidence_ledger.json", self.ledger)

    def publish(self, name, member, content, inputs, receipt=None):
        if name in self.nodes:
            raise ValueError("Use a new artifact id for each revision")
        for parent in inputs:
            self.current(parent)
        node = dict(
            member=member,
            depth=1 + max((self.nodes[k]["depth"] for k in inputs), default=-1),
            content=content,
            inputs=inputs,
            receipt_id=receipt,
            stale=False,
        )
        self.nodes[name] = node
        save(self.run / "lineage.json", self.nodes)
        return node

    def current(self, name):
        node = self.nodes[name]
        if node["stale"]:
            raise ValueError(f"Superseded evidence: {name}")
        return node

    def producer(self, rid):
        for name, node in self.nodes.items():
            if node["receipt_id"] == rid:
                self.current(name)
                return name
        raise KeyError(rid)

    def metric_hint(self, rid):
        metrics = self.receipts[rid]["metrics"]
        if len(metrics) <= 5:
            return f"Choose a metric from {rid}: {', '.join(metrics)}"
        return (f'{rid} has {len(metrics)} metrics. Search evidence(query="{rid}") '
                '(research_evidence in OpenCode) and follow next.')

    def measurement(self, rid, key):
        metrics = self.receipts[rid]["metrics"]
        if key not in metrics:
            raise ValueError(f"Unknown metric {key!r}. {self.metric_hint(rid)}")
        return metrics[key]

    def ancestors(self, names):
        pending = set(names)
        for name, node in reversed(self.nodes.items()):
            if name in pending:
                pending.update(node["inputs"])
        return {k: self.current(k) for k in self.nodes if k in pending}

    def invalidate(self, name):
        # Publication order is topological because all inputs already exist.
        affected = {name}
        self.nodes[name]["stale"] = True
        for key, node in self.nodes.items():
            if affected.intersection(node["inputs"]):
                node["stale"] = True
                affected.add(key)
        save(self.run / "lineage.json", self.nodes)
        expired = {self.nodes[k]["receipt_id"] for k in affected}
        for aspects in self.ledger.values():
            for rows in aspects.values():
                for row in rows:
                    if row["receipt"] in expired:
                        row["stale"] = True
        if self.ledger:
            save(self.run / "evidence_ledger.json", self.ledger)
        return sorted(affected)

    def sign(self, obj):
        return hmac.digest(self.key, encode(obj).encode(), "sha256").hex()

    def read_export(self, rid):
        meta = self.receipts[rid]["export"]
        path = self.run / rid / ("artifact." + meta["format"])
        if meta["format"] == "files":
            return {name: (path / name).read_bytes() for name in meta["files"]}
        return path.read_bytes()

    def exports(self, inputs):
        files = {}
        for name in inputs:
            rid = self.current(name)["receipt_id"]
            if rid and (meta := self.receipts[rid].get("export")):
                data = self.read_export(rid)
                if not export_matches(data, meta):
                    raise ValueError(f"Artifact changed: {name}")
                files[name] = data
        return files

    def issue(self, member, script, snapshot, inputs, result, predict=None):
        rid = "r" + uuid.uuid4().hex[:12]
        folder = self.run / rid
        folder.mkdir()
        (folder / "experiment.py").write_text(script)
        stdout = result.pop("stdout")
        (folder / "stdout").write_text(stdout)
        log = result.pop("log", "")
        if log:
            (folder / "log").write_text(log)
        (folder / "stderr").write_text(result.pop("stderr"))
        export = result.pop("export", None)
        figure = None
        metrics, labels, keys, metadata = {}, {}, [], None
        if result["status"] == "completed":
            try:
                output = read_result(stdout)
                metrics, labels = output["metrics"], output["labels"]
                keys = output.get("plot", [])
                missing = set(plot_keys(keys)) - metrics.keys()
                if missing:
                    raise ValueError(f"Plot references missing metrics: {sorted(missing)}")
                metadata = export_info(export, output.get("export"))
                if predict and (not metadata or metadata["format"] == "files"):
                    raise ValueError("A prediction program requires a frozen artifact")
                if keys:
                    figure = chart(metrics, keys)
            except ExplorationLog as exc:
                if export is None and not predict:
                    result["status"] = "explored"
                else:
                    result.update(status="invalid_output", error=str(exc))
            except (
                ValueError,
                KeyError,
                TypeError,
                OverflowError,
                csv.Error,
                AttributeError,
            ) as exc:
                metrics, labels, keys, metadata = {}, {}, [], None
                result.update(status="invalid_output", error=str(exc))
        if metadata:
            path = folder / ("artifact." + metadata["format"])
            if metadata["format"] == "files":
                path.mkdir()
                for name, data in export.items():
                    (path / name).write_bytes(data)
            else:
                path.write_bytes(export)
        if predict:
            (folder / "predict.py").write_text(predict)
        if figure:
            (folder / "figure.svg").write_text(figure)
        body = dict(
            receipt_id=rid,
            run=self.run.name,
            member=member,
            timestamp_ns=time.time_ns(),
            input_artifact_ids=list(inputs),
            inputs_sha256=digest(encode(inputs)),
            data_sha256=snapshot,
            script_sha256=digest(script),
            stdout_sha256=digest(stdout),
            export=metadata,
            predict_sha256=digest(predict) if predict else None,
            input_files={
                name: self.receipts[rid_in]["export"]["sha256"]
                for name in inputs
                if (rid_in := self.current(name)["receipt_id"]) and self.receipts[rid_in]["export"]
            },
            metrics=metrics,
            labels=labels,
            plot=keys,
            figure_sha256=digest(figure) if figure else None,
            **result,
        )
        receipt = dict(body, signature=self.sign(body))
        save(folder / "receipt.json", receipt)
        self.receipts[rid] = receipt
        return receipt

    def verify(self, rid):
        try:
            return self._verify_files(rid)
        except (FileNotFoundError, json.JSONDecodeError):
            return False

    def _verify_files(self, rid):
        folder = self.run / rid
        stored = json.loads((folder / "receipt.json").read_text())
        if stored != self.receipts[rid]:
            return False
        signature = stored.pop("signature")
        inputs = {k: self.nodes[k]["content"] for k in stored["input_artifact_ids"]}
        return (
            hmac.compare_digest(self.sign(stored), signature)
            and (
                "stdout_sha256" not in stored
                or digest((folder / "stdout").read_text()) == stored["stdout_sha256"]
            )
            and stored["receipt_id"] == rid
            and stored["run"] == self.run.name
            and stored["inputs_sha256"] == digest(encode(inputs))
            and (
                not stored.get("predict_sha256")
                or digest((folder / "predict.py").read_text())
                == stored["predict_sha256"]
            )
            and (
                not stored.get("export")
                or export_matches(self.read_export(rid), stored["export"])
            )
            and stored["script_sha256"]
            == digest((folder / "experiment.py").read_text())
            and (
                not stored["plot"]
                or stored["figure_sha256"]
                == digest((folder / "figure.svg").read_text())
            )
        )

    def inspect_figure(self, rid):
        receipt = self.receipts[rid]
        if not receipt["plot"] or not self.verify(rid):
            raise ValueError("A verified figure is required")
        payload = {
            "receipt": rid,
            "figure_sha256": receipt["figure_sha256"],
            "plot": receipt["plot"],
            "values": {k: receipt["metrics"][k] for k in plot_keys(receipt["plot"])},
        }
        return {**payload, "signature": self.sign(payload)}
