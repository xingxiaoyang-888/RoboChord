"""Three Cartesian slides and two independently actuated fingers, in SI units."""

import xml.etree.ElementTree as ET

# Fixed slides carry a crossbeam. Only the end effector makes contact.
_FRAME = """
<body name="gantry">
  <geom type="box" pos="-.53 .36 .235" size=".016 .016 .235" rgba=".18 .24 .3 1"/>
  <geom type="box" pos=".53 .36 .235" size=".016 .016 .235" rgba=".18 .24 .3 1"/>
  <geom type="box" pos="-.53 .36 .008" size=".04 .036 .008" rgba=".08 .32 .39 1"/>
  <geom type="box" pos=".53 .36 .008" size=".04 .036 .008" rgba=".08 .32 .39 1"/>
  <geom type="box" pos="0 .36 .47" size=".55 .017 .017" rgba=".23 .3 .38 1"/>
  <geom type="box" pos="0 .342 .47" size=".545 .002 .005" rgba=".74 .8 .83 1"/>
  <body name="gantry_x" gravcomp="1">
    <joint name="gantry_x" type="slide" axis="1 0 0" range="-.42 .42"/>
    <geom type="box" pos="0 .36 .47" size=".056 .04 .030" rgba=".09 .43 .54 1" mass=".35"/>
    <geom type="box" pos="-.033 .025 .425" size=".012 .36 .016" rgba=".28 .35 .42 1" mass=".2"/>
    <geom type="box" pos=".033 .025 .425" size=".012 .36 .016" rgba=".28 .35 .42 1" mass=".2"/>
    <body name="gantry_y" gravcomp="1">
      <joint name="gantry_y" type="slide" axis="0 1 0" range="-.28 .28"/>
      <geom type="box" pos="0 0 .421" size=".049 .038 .026" rgba=".08 .42 .53 1" mass=".28"/>
      <body name="wrist" pos="0 0 .235" gravcomp="1">
        <joint name="gantry_z" type="slide" axis="0 0 1" ref=".235" range=".018 .29"/>
        <geom type="cylinder" pos="0 0 .235" size=".013 .18" rgba=".62 .71 .75 1" mass=".12"/>
        <geom name="palm" type="box" pos="0 0 .067" size=".023 .072 .016" rgba=".12 .22 .28 1" mass=".16"/>
        <geom type="box" pos="0 0 .085" size=".024 .034 .006" rgba=".95 .57 .15 1" mass=".03"/>
        <site name="tcp" size=".002" rgba="0 0 0 0"/>
      </body>
    </body>
  </body>
</body>
"""


def add_gantry(root: ET.Element) -> None:
    world, motor = root.find("worldbody"), root.find("actuator")
    if world is None or motor is None:
        raise ValueError("Gantry requires worldbody and actuator sections")
    frame = ET.fromstring(_FRAME)
    world.append(frame)
    for geom in frame.iter("geom"):
        if geom.get("name") != "palm":
            geom.attrib.update(contype="0", conaffinity="0")
    wrist = frame.find(".//body[@name='wrist']")
    assert wrist is not None
    for name, sign in (("front", -1), ("rear", 1)):
        finger = ET.SubElement(wrist, "body", name=name, pos=f"0 {sign * 0.062} 0", gravcomp="1")
        ET.SubElement(
            finger,
            "joint",
            type="slide",
            axis=f"0 {sign} 0",
            name=name,
            ref=".055",
            range="0 .055",
        )
        ET.SubElement(
            finger,
            "geom",
            type="box",
            pos="0 0 .023",
            size=".014 .005 .031",
            rgba=".47 .57 .63 1",
            contype="0",
            conaffinity="0",
            mass=".04",
        )
        ET.SubElement(
            finger,
            "geom",
            name=f"{name}_pad",
            type="box",
            size=".019 .007 .016",
            rgba=".08 .14 .18 1",
            mass=".018",
            friction="2.2 .01 .001",
            priority="2",
            condim="4",
            solref=".004 1",
            solimp=".99 .999 .001",
        )
    for joint in frame.iter("joint"):
        key = joint.attrib["name"]
        kp, kv = (4200, 35) if key in ("front", "rear") else (6000, 150)
        ET.SubElement(
            motor,
            "position",
            joint=key,
            name=key,
            kp=str(kp),
            kv=str(kv),
            ctrlrange=joint.attrib["range"],
        )
