"""Run the authors' OTS test (class `main` in main.py) and keep every prediction.

The loop is the one of main.test(); the only additions are the CSV files, resuming, and the
comparison with the paper. Labels (folder names) are used only after the prediction is made.
Options are read from the environment, see the header of the Dockerfile.
"""
import collections
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import device  # noqa: E402
import functions  # noqa: E402
from config import cfg  # noqa: E402
from main import main as OTS  # noqa: E402

DATA = os.environ.get("DATA_DIR", "/data")
CKPT = os.path.join(DATA, "dl", "ckpt")
LIMIT = float(os.environ.get("TIME_LIMIT", "inf"))
EVERY = int(os.environ.get("EVERY", "1"))
# set: (class list, weights, paper accuracy, tolerance in points, table)
SETS = {
    "places7": ("places365_7.txt", "resnet50_7.pth.tar", 90.1, 1.0, "II"),
    "places14": ("places365_14.txt", "resnet50_14.pth.tar", 85.9, 1.0, "IV"),
    "sun": ("sunrgbd.txt", "resnet50_7.pth.tar", 70.6, 2.0, "III"),
    # only for information, see prepare_data.py
    "bedchamber": ("places365_14.txt", "resnet50_14.pth.tar", None, None, None),
}


def check_keys(model, path):
    ckpt = torch.load(os.path.join(CKPT, path), map_location="cpu")
    pairs = [
        (model.seg_model.encoder, torch.load(cfg.MODEL.weights_encoder, map_location="cpu")),
        (model.seg_model.decoder, torch.load(cfg.MODEL.weights_decoder, map_location="cpu")),
        (model.obj_model, ckpt["obj_state_dict"]),
        (model.classifier, ckpt["classifier_state_dict"]),
    ]
    for module, saved in pairs:
        own = module.state_dict()
        same = sum(k in own and torch.equal(own[k].cpu(), v) for k, v in saved.items())
        print("[weights] {}: {} tensors, {} equal to the file, missing {}, unexpected {}".format(
            type(module).__name__, len(own), same, sorted(set(own) - set(saved)), sorted(set(saved) - set(own))))


def evaluate(name, start, out):
    classes, weights = SETS[name][:2]
    images = sorted(functions.get_img_list(os.path.join(DATA, name, "val")))[::EVERY]
    path = os.path.join(out, name + ".csv")
    done = set()
    if os.path.exists(path):
        with open(path) as handle:
            done = {row[0] for row in csv.reader(handle)}
    todo = [i for i in images if os.path.relpath(i, DATA) not in done]
    if todo:
        args = functions.default_argument_parser().parse_args(
            ["--cls-file", "data/" + classes, "--ckpt", os.path.join(CKPT, weights)])
        cfg.list_test = [{"fpath_img": i} for i in todo]
        model = OTS(cfg, args)
        check_keys(model, weights)
        with open(path, "a", newline="") as handle, torch.no_grad():
            writer = csv.writer(handle)
            for batch in model.test_data:
                batch = batch[0]
                feature = model.get_object_feature((256, 256), batch["img_data"], batch)
                logit = model.classifier(model.obj_model(feature))
                predicted = functions.classify_step(logit, model.classes)
                image = batch["info"]
                writer.writerow([os.path.relpath(image, DATA), image.split("/")[-2], predicted]
                                + ["{:.4f}".format(v) for v in logit[0].tolist()])
                handle.flush()
                if time.time() - start > LIMIT:
                    print("[demo] time limit reached in {}; run again to continue".format(name))
                    sys.exit(3)
    with open(path) as handle:
        wanted = {os.path.relpath(i, DATA) for i in images}
        rows = [row for row in csv.reader(handle) if row[0] in wanted]
    if len(rows) != len(images):
        sys.exit("[demo] {}: {} predictions for {} images".format(name, len(rows), len(images)))
    return rows


def main():
    chosen = device.select()
    out = os.environ.get("OUT_DIR", os.path.join(DATA, "results" if chosen == "gpu" else "results_cpu"))
    os.makedirs(out, exist_ok=True)
    cfg.merge_from_file("config/resnet.yaml")
    cfg.MODEL.weights_encoder = os.path.join(CKPT, "encoder_epoch_20.pth")
    cfg.MODEL.weights_decoder = os.path.join(CKPT, "decoder_epoch_20.pth")
    start = time.time()
    passed = True
    names = os.environ.get("SETS", "places7 places14 sun bedchamber").split()
    for name in names:
        if not os.path.isdir(os.path.join(DATA, name, "val")):
            sys.exit("[demo] no images in {}/{}/val: run docker/fetch_data.sh first".format(DATA, name))
    results = [(name, evaluate(name, start, out)) for name in names]
    judged = [name for name in names if name != "bedchamber"]
    for name, rows in results:
        if name == "bedchamber":
            continue
        paper, tolerance, table = SETS[name][2:]
        total, right = collections.Counter(), collections.Counter()
        for row in rows:
            total[row[1]] += 1
            right[row[1]] += row[1] == row[2]
        accuracy = 100.0 * sum(right.values()) / len(rows)
        per_class = {c: 100.0 * right[c] / total[c] for c in sorted(total)}
        ok = abs(accuracy - paper) <= tolerance
        passed = passed and ok
        print("[demo] {}: accuracy {:.2f} % ({}/{}), mean class accuracy {:.2f} %, paper Table {} {} % +-{}: {}".format(
            name, accuracy, sum(right.values()), len(rows), sum(per_class.values()) / len(per_class),
            table, paper, tolerance, "sample, no verdict" if EVERY > 1 else "ok" if ok else "OUTSIDE"))
        print("       " + ", ".join("{} {:.0f} ({})".format(c, v, total[c]) for c, v in per_class.items()))
    rows = dict(results)
    if "bedchamber" in rows and "places14" in rows:
        joined = rows["places14"] + rows["bedchamber"]
        right = sum(row[1] == row[2] for row in joined)
        print("[demo] for information, places14 plus the 100 'bedchamber' images as bedrooms: "
              "{:.2f} % ({}/{})".format(100.0 * right / len(joined), right, len(joined)))
    if not judged:
        return 0
    if EVERY > 1:
        print("[demo] only every {}th image was used: no verdict".format(EVERY))
        return 0
    print("[demo] RESULT: {} ({})".format("PASS" if passed else "FAIL", " ".join(judged)))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
