"""Read individual PvZ artwork sprites from the configured local Steam archive."""
from io import BytesIO
from pathlib import Path
from struct import unpack

from PIL import Image

from portable.env import DEFAULT_CONFIG, steam_resources

XOR = bytes(index ^ 0xF7 for index in range(256))
SHEET = "images/packet_plants.png"
PACKET_COLUMNS = dict(zip((4, 6, 12, 23, 27, 30, 41, 47, 32, 34, 39, 44, 46), range(13)))
REANIM = (
    "peashooter_head", "sunflower_head", "cherrybomb_left1", "wallnut_body", None, "snowpea_head",
    None, "peashooter_head", "puffshroom_head", "sunshroom_head", "fumeshroom_head", "gravebuster_head",
    None, "scaredyshroom_head", "iceshroom_head", "doomshroom_body", "lilypad_body", "squash_body",
    "threepeater_head", "tanglekelp_body", "jalapeno_body", "caltrop_body", "torchwood_body", None,
    "seashroom_head", "plantern_body", "cactus_body1", None, "splitpea_head", "starfruit_body",
    None, "magnetshroom_head1", None, "pot_top", None, "coffeebean_head1", "garlic_body1",
    "umbrellaleaf_body", "marigold_head", None, "gatlingpea_head", None, "gloomshroom_head",
    "cattail_head", None, "goldmagnet_head1", None, None, "imitater_body",
)


def archive_images(names):
    if not DEFAULT_CONFIG.is_file():
        return {}
    pak = Path(steam_resources(DEFAULT_CONFIG)) / "main.pak"
    if not pak.is_file():
        return {}
    with pak.open("rb") as stream:
        if stream.read(8).translate(XOR) != b"\xc0\x4a\xc0\xba\0\0\0\0":
            return {}
        index = {}
        offset = 0
        while flags := stream.read(1).translate(XOR):
            if flags[0] & 0x80:
                break
            size = stream.read(1).translate(XOR)
            name = stream.read(size[0]).translate(XOR).decode("ascii").replace("\\", "/").lower()
            length, _ = unpack("<IQ", stream.read(12).translate(XOR))
            if name in names:
                index[name] = offset, length
            offset += length
        start = stream.tell()
        images = {}
        for name, (position, length) in index.items():
            stream.seek(start + position)
            with Image.open(BytesIO(stream.read(length).translate(XOR))) as image:
                images[name] = image.convert("RGBA")
    return images


def plant_art():
    names = {i: f"reanim/{name}.png" for i, name in enumerate(REANIM) if name}
    names["ladder"] = "reanim/zombie_ladder_1.png"
    images = archive_images({SHEET, *names.values()})
    art = {i: images[name] for i, name in names.items() if name in images}
    if sheet := images.get(SHEET):
        width = sheet.width // len(PACKET_COLUMNS)
        for i, col in PACKET_COLUMNS.items():
            piece = sheet.crop((col * width, 0, (col + 1) * width, sheet.height))
            if box := piece.getbbox():
                art[i] = piece.crop(box)
    return {i: image.crop(image.getbbox()) for i, image in art.items() if image.getbbox()}
