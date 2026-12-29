# LOOM-data

**How can one policy learn from demonstrations made with different robots,
or even without a robot?**

Imagine a robot twisting a cap off a bottle. Its left gripper holds the
bottle steady while its right gripper turns the cap. Now imagine a person
doing the same thing with two tracked handheld grippers.

The two demonstrations have no robot commands in common. What they share
is **the relationship between what the cameras saw and how the hands moved**.
LOOM-data captures that relationship in a form a single policy can learn from.

## From observation to action

Pause either recording just before the turn. Given the scene and the
instruction, where will each hand be a moment later? How open will it be?

The answer is already in the next part of the recording. LOOM-data pairs
images and instructions with measured hand poses and gripper openings.
It uses the same point and axes on each gripper across devices.
[LOOM-policy](https://github.com/BotRunner64/LOOM-policy/blob/main/docs/policy.md#one-base-for-all-50-targets)
then describes each future pose relative to where that hand is now.

The left hand stays still and the right hand turns, regardless of where
either recording puts the origin of the room. Keeping the full trajectory
also lets the learner choose how far ahead to predict, from the first
moment of the turn to the whole twist.

[Trajectory contract](docs/contract/data/trajectory.md) ·
[Video contract](docs/contract/data/video.md) ·
[Image contract](docs/contract/data/image.md) ·
[Convert a sample](docs/usage.md#convert-a-sample) ·
[Try it offline](docs/development.md#run-a-small-conversion-offline)

## Choose a source

The source guides explain how each recording is interpreted and what evidence
supports the conversion.

- **Robot joint measurements** — [ABC-130K](docs/sources/abc130k.md) and [MolmoAct2](docs/sources/molmoact2.md)
- **Handheld trackers** — [HiFi-UMI](docs/sources/hifi_umi.md)
- **Robot end-effector poses** — [Galaxea](docs/sources/galaxea.md), [AgiBot World 2026](docs/sources/agibotworld2026.md) and [AgiBot World Beta](docs/sources/agibotworld_beta.md)

## Work with the data

- [Run a conversion](docs/usage.md) or [add a source](docs/development.md#add-a-source).
- [Read a LOOM episode](docs/contract/data/trajectory.md#read-an-episode-in-python) or [inspect it in the viewer](docs/usage.md#inspect-a-layout).
- [Index multiple sources](docs/contract/catalog.md) or [link reference candidates](docs/contract/pairing.md).
- [Read task and subtask annotations](docs/contract/annotation.md).
- [Review anomaly and cleaning rules](docs/contract/anomaly.md) or [pack videos for training](docs/usage.md#pack-videos-for-training).
