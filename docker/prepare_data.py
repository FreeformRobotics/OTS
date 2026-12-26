"""Lay out the test images as <set>/val/<class>/<image>, the form main.py expects.

Places365: official validation images of the 7 and 14 classes. The folder `bedchamber` holds the 100
images of that official class: the authors' related repository FreeformRobotics/BORM counts them as
bedrooms in its Places365-14 test list (1500 images instead of 1400). SUN RGB-D: official test split
(allsplit.mat), images whose scene.txt is exactly one of the 7 class names.
"""
import collections
import os
import tarfile
import zipfile

import scipy.io

DATA = os.environ.get("DATA_DIR", "/data")
DL = os.path.join(DATA, "dl")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def class_names(name):
    with open(os.path.join(REPO, "data", name)) as handle:
        return [line.split("\t")[1].strip() for line in handle if "\t" in line]


def save(blob, *parts):
    path = os.path.join(DATA, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(blob)


def places():
    with tarfile.open(os.path.join(DL, "filelist_places365-standard.tar")) as tar:
        cats = tar.extractfile("categories_places365.txt").read().decode().split("\n")
        val = tar.extractfile("places365_val.txt").read().decode().split("\n")
    # "/b/balcony/interior 33" -> "balcony-interior"
    names = {int(c.split()[1]): c.split()[0][3:].replace("/", "-") for c in cats if c.strip()}
    label = {v.split()[0]: names[int(v.split()[1])] for v in val if v.strip()}
    sets = {"places7": class_names("places365_7.txt"), "places14": class_names("places365_14.txt")}
    count = collections.Counter()
    with tarfile.open(os.path.join(DL, "val_256.tar")) as tar:
        for member in tar:
            image = os.path.basename(member.name)
            for name, classes in sets.items():
                if member.isfile() and label.get(image) in classes:
                    save(tar.extractfile(member).read(), name, "val", label[image], image)
                    count[name, label[image]] += 1
            if member.isfile() and label.get(image) == "bedchamber":
                save(tar.extractfile(member).read(), "bedchamber", "val", "bedroom", image)
                count["bedchamber", "bedroom"] += 1
    return count


def sun():
    with zipfile.ZipFile(os.path.join(DL, "SUNRGBDtoolbox.zip")) as box:
        with box.open("SUNRGBDtoolbox/traintestSUNRGBD/allsplit.mat") as handle:
            split = scipy.io.loadmat(handle, squeeze_me=True)
    test = [p.split("/data/SUNRGBD/")[1].strip("/") for p in split["alltest"]]
    classes = class_names("sunrgbd.txt")
    count = collections.Counter()
    with zipfile.ZipFile(os.path.join(DL, "SUNRGBD.zip")) as archive:
        images = {}
        for name in archive.namelist():
            head, tail = os.path.split(name)
            if tail.endswith(".jpg") and os.path.basename(head) == "image":
                images["/".join(head.split("/")[1:-1])] = name
        for folder in test:
            scene = archive.read("SUNRGBD/" + folder + "/scene.txt").decode().strip()
            count["sun test, all scenes", ""] += 1
            if scene in classes:
                save(archive.read(images[folder]), "sun", "val", scene, folder.replace("/", "__") + ".jpg")
                count["sun", scene] += 1
    return count


if __name__ == "__main__":
    total = places()
    if not os.environ.get("SKIP_SUN"):
        total += sun()
    for key, number in sorted(total.items()):
        print(*key, number)
