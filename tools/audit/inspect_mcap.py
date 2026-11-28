"""Read-only topic and timing inventory for local Reality Check MCAP samples."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
import numpy as np
import yaml


TRAJ = "/joint_trajectory_controller/joint_trajectory"
STATE = "/joint_trajectory_controller/controller_state"
GRIP = "/gripper/finger_position_controller/commands"


def stamp_ns(s):
    return s.sec * 1_000_000_000 + s.nanosec


def stamps(msg):
    if hasattr(msg, "header"):
        return [stamp_ns(msg.header.stamp)]
    return [stamp_ns(t.header.stamp) for t in getattr(msg, "transforms", [])]


def inspect(path):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
        digest = sha.hexdigest()
        f.seek(0)
        bag = make_reader(f, validate_crcs=True, decoder_factories=[DecoderFactory()])
        summary = bag.get_summary()
        stats = summary.statistics
        duration = (stats.message_end_time - stats.message_start_time) / 1e9
        metadata = yaml.safe_load((path.parent / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        expected = {t["topic_metadata"]["name"]: (t["topic_metadata"]["type"], t["message_count"])
                    for t in metadata["topics_with_message_count"]}
        data, headers = defaultdict(list), defaultdict(list)
        observed_layouts, grip_payloads = Counter(), Counter()
        first_traj = first_state = None
        for schema, channel, message, decoded in bag.iter_decoded_messages():
            topic = channel.topic
            data[topic].append((message.log_time, message.publish_time))
            headers[topic].extend(message.log_time - s if s else None for s in stamps(decoded))
            if topic == TRAJ:
                points = [(len(p.positions), len(p.velocities), len(p.accelerations), len(p.effort), stamp_ns(p.time_from_start))
                          for p in decoded.points]
                observed_layouts[(tuple(decoded.joint_names), tuple(points))] += 1
                if first_traj is None:
                    first_traj = (message.log_time, message.publish_time, stamp_ns(decoded.header.stamp),
                                  [p.positions for p in decoded.points])
            elif topic == STATE and first_state is None:
                first_state = {key: getattr(decoded, key).positions for key in ("reference", "feedback", "error", "output")}
            elif topic == GRIP:
                grip_payloads[tuple(decoded.data)] += 1

        print(f"## {path.name}\n\nSHA-256: `{digest}`; {stats.message_count:,} messages over {duration:.6f} s.\n")
        print("| Topic | Type | N | Bag-average Hz | Active-span Hz | Median log gap (ms) | Median log−publish (ms) | Header nonzero/total | Median log−header (ms) |")
        print("|---|---|---|---|---|---|---|---|---|")
        for ident, channel in sorted(summary.channels.items(), key=lambda item: item[1].topic):
            topic = channel.topic
            name = summary.schemas[channel.schema_id].name
            count = stats.channel_message_counts.get(ident, 0)
            assert expected[topic] == (name, count) and len(data[topic]) == count
            samples = np.asarray(data[topic], dtype=np.int64)
            offsets = [x for x in headers[topic] if x is not None]
            gap = np.diff(samples[:, 0]) if count else np.array([])
            active_hz = f"{(count - 1) / (gap.sum() / 1e9):.2f}" if gap.size and gap.sum() else "—"
            loggap = f"{np.median(gap) / 1e6:.3f}" if gap.size else "—"
            pub = f"{np.median(samples[:, 0] - samples[:, 1]) / 1e6:.3f}" if count else "—"
            head = f"{np.median(offsets) / 1e6:.3f}" if offsets else "—"
            print(f"| `{topic}` | `{name}` | {count} | {count / duration:.2f} | {active_hz} | {loggap} | {pub} | {len(offsets)}/{len(headers[topic])} | {head} |")
        for topic in sorted(expected.keys() - {c.topic for c in summary.channels.values()}):
            name, count = expected[topic]
            assert count == 0
            print(f"| `{topic}` | `{name}` | 0 | 0.00 | — | — | — | 0/0 | — |")
        assert stats.message_count == metadata["message_count"] == sum(map(len, data.values()))
        if observed_layouts:
            print("\nTrajectory payload layout: (positions, velocities, accelerations, effort counts, point time_from_start ns).")
            for (names, points), count in observed_layouts.most_common(5):
                print(f"- {count}×: `{list(names)}`, `{list(points)}`")
            print(f"- First arm trajectory: log ns, publish ns, header ns, point positions = `{first_traj}`")
        if first_state:
            print(f"- First controller state position arrays: `{first_state}`")
        if grip_payloads:
            values = [x[0] for x in grip_payloads if x]
            print(f"- Gripper command: array lengths `{sorted({len(x) for x in grip_payloads})}`, "
                  f"first-element range {min(values):.6f}–{max(values):.6f}, most common {grip_payloads.most_common(3)}.")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing MCAPs and their metadata.yaml files")
    samples = sorted(parser.parse_args().root.rglob("*.mcap"))
    if not samples:
        parser.error("no MCAP samples found")
    print("# Sampled MCAP topic inventory\n")
    print("Rates and timestamp offsets are observed bag properties, not calibrated source-clock errors. "
          "Header counts count TF transform stamps individually. Counts/types checked against ROS bag metadata.\n")
    for sample in samples:
        inspect(sample)
