# 3D Bounding Box Prediction - My Approach
## TL;DR

Point cloud based model (PointNet style encoder) predicting 3D bounding boxes (center, dimensions, rotation) from masked object points. Full pipeline: preprocessing, dataset loading, training, evaluation, visualization, ONNX export.

**Results (214 held out test objects, never seen in training):**

| Metric | Mean | Median |
|---|---|---|
| Center error | 3.1cm | 2.1cm |
| Dimension error | 4.5cm | 4.0cm |
| Rotation error | 107.4 deg | 110.9 deg |
| 3D IoU | 0.271 | 0.259 |

Center and size prediction work well. Rotation is the clear weak point.

**What actually worked:** centering each object's points around their own centroid before the model sees them, instead of using raw absolute positions. Cut center error by two thirds and roughly tripled 3D IoU.

**What I tried for rotation that didn't work, and why that's still useful:** a more geometrically exact loss (geodesic distance) made it slightly worse, not better. Giving the model color in addition to position also made it slightly worse.Bucketing test objects by how cube shaped they are showed almost no correlation with error, which at the time seemed to rule out symmetry ambiguity. Later I realized my assumption there was too narrow: I'd only been checking whether objects looked like a cube, but every rectangular box, not just cubes, looks identical after a 180 degree rotation about its own axes, so the single labeled ground truth is only one of 4 equally valid answers. Rescoring against the best of those 4 for every object dropped rotation error from 107 to 68 degrees. A random guess scored the same fair way lands at 77 degrees, so the model is doing real, meaningful work, just less than the raw number showed, and label ambiguity really was a bigger part of the story than my first test found.

**What I'd try next with more time:** farthest point sampling instead of random sampling, and a loss that allows symmetric objects more than one valid rotation instead of forcing one fixed answer.

Full reasoning, code walkthrough, and all experiments below.

---


![Pipeline architecture](docs/architecture_diagram.svg)


## How I understood the problem


When I first opened the dataset I had four things per scene: an RGB image, a point cloud, an instance mask, and ground truth 3D boxes given as 8 corner points. Before writing any code I sat with this for a bit and thought about what it actually represents. Sereact works on robotic bin and shelf picking, so I read this as a simulation of their real problem. A camera looks into a bin, and for every object it needs to know where it is, how big it is, and which way it's facing, so a robot arm can actually plan a grasp. The mask already tells me which pixels belong to which object, so detection is solved for me. My actual job is: given one object's segmented points, estimate its true 3D box.

## My first instinct, and why it was wrong

My first instinct, probably because I've seen autonomous driving datasets before, was that describing orientation only needs one angle, the way a car spins flat on a road. So I started writing the box conversion code around that assumption.

Before building anything on top of it I tested it against one real object's ground truth corners, just as a sanity check. It failed badly, around 0.18 meters of error, way too big to be rounding noise. That told me something was actually wrong, not just a small bug I could shrug off.

I checked whether the box's three axes were even orthogonal, since if they weren't, the shape itself would be the problem. They were, almost perfectly. So the shape was fine, the assumption about rotation wasn't. These boxes tilt in full 3D, not flat. Once I thought about it more this made sense, since this is a camera coordinate frame where z is depth from the camera, not gravity. There's no shared "up" the way there is for a car on a road.

So I had to rethink the output. I looked at three ways to represent rotation:

A single angle, 2 numbers, already ruled out by the test above.

Euler angles, 3 numbers, mathematically enough but known to cause real training problems. Angle wraparound and gimbal lock make the gradients unstable in ways that trip up neural networks.

A 6D continuous rotation representation from Zhou et al. 2019. 6 raw numbers turned into a proper rotation matrix through Gram-Schmidt. No wraparound, no ambiguity, and it trains more smoothly than the other two.

I went with the 6D version. So instead of the 8 numbers I originally expected, center 3, dims 3, angle 2, the model needs 12 numbers: center 3, dims 3, rotation 6.

I kept all this box math, corners to center/dims/rotation and back, in its own file called geometry.py, separate from the model or data loading code. I wanted to test this math on its own with real numbers before trusting it inside training. I even kept the exact object that caught my original bug as a permanent test, so if I break this logic again later it fails loudly instead of quietly.

## Preprocessing, and what I actually checked before guessing

Before picking numbers like how many points per object, I wanted real evidence instead of just copying a default from somewhere.

How many points to sample per object. Objects have wildly different point counts. I checked all 200 scenes, 1,917 objects total, and the median was around 3,800 points, ranging from 2 up to over 60,000. My first guess was 512, since I'd seen that number used elsewhere. But looking at the real numbers, only 9% of objects even had fewer than 512 points. For the other 91% I'd be throwing away most of the real shape every time. I raised it to 1024. Still a compromise, but a much more justified one.

Filtering broken objects. That same check surfaced something I hadn't expected, some objects had as few as 2 or 3 real points. There's no shape to learn from that, it's basically noise. I excluded anything under 50 points before it could ever become a training sample.

For every object I kept, preprocessing does this: pull its points out using the mask, resample to exactly 1024 points, randomly repeating some if it had fewer than that, then convert its ground truth corners into center/dims/rotation using the geometry code.

## Why I went with a point cloud model

Each object comes in as a scattered, unordered set of 3D points. No fixed grid, no meaningful order between points. A regular CNN is built for grid shaped image data so it doesn't really fit here. I used a PointNet style architecture instead, since it's built for exactly this. Run the same small network on every point individually, then squash all of them down with max pooling into one fixed size summary of the whole object, no matter how many points came in or what order they were in.

Concretely, a small shared MLP takes each point from 3 numbers up to 256, the same weights applied to every point. Max pooling keeps only the strongest value seen across all 1024 points for each of those 256 features, collapsing everything into one 256 number description of the object. A second smaller MLP turns that into the final 12 numbers.
![Model internal flow](docs/model_flow_diagram.svg)

## The centroid thing, my biggest actual improvement

After my first real training run, center and dimension prediction were learning fine, but rotation got stuck around 106 to 110 degrees of error, barely better than guessing randomly, which averages around 126 degrees. My first thought was maybe a lot of objects are near cubic, since a cube looks the same after certain rotations, so there'd genuinely be no single right answer. I checked this directly, and only 5.9% of objects were close to cube shaped, so that alone couldn't be the main reason. To check more carefully, I later grouped the held out test objects by how cube like they were and looked at rotation error per group. If symmetry were driving the plateau, near cubic objects should show clearly higher error. They didn't: 107.4 degrees mean for clearly elongated objects, 104.2 for medium, 110.1 for near cubic, and a correlation of -0.04 between cubeness and rotation error, essentially none. Later, going back over this, I realized I'd actually made a mistake in how narrow that first test was. Cubeness only captures whether an object looks like a cube, but I'd missed that every rectangular box, regardless of aspect ratio, has a 4 fold rotational ambiguity: rotate it 180 degrees about any of its own 3 axes and it looks geometrically identical from the points alone. If the dataset's corner labeling picked one of these 4 equally valid orientations somewhat arbitrarily, the model would be penalized for correct answers that just didn't match the specific label chosen, on every object, not just cube shaped ones. That actually fits the flat, uncorrelated error I measured across cubeness buckets better than my original conclusion did.

I tested this directly, without retraining, by rescoring the existing model's predictions against the best of the 4 physically equivalent ground truth orientations for each object, instead of just the one labeled orientation. Rotation error dropped from 107 to 68 degrees. To check this wasn't just a statistical artifact of getting 4 chances instead of 1, I scored a random, untrained rotation the same fair way too, which landed at 77 degrees. So part of the original 107 degree number really was label ambiguity inflating the error, and the model is doing real, meaningful work, about 9 degrees better than random once scored fairly, though there's still a genuine gap left beyond just the symmetry explanation.

To see this concretely rather than just as an average, I visualized a few test objects showing the original label, the best matching symmetric equivalent, and the prediction, all three overlaid. The pattern is honest, not a clean win: some objects improved a lot once scored fairly, one dropped from 161 to 100 degrees, some didn't change at all because the original label already happened to be the closest match, and even the improved numbers still show a visibly real rotation mistake in the image, not a near-perfect match hiding behind a slightly worse score. So the symmetry correction is real and worth reporting, but it explains part of the gap, not all of it, there's still genuine room for the model to improve beyond what relabeling accounts for.

![Symmetry-aware comparison](outputs/predictions_symmetry_aware/sym_example_01_a0818baa_obj15.png)

Thinking about it more, I realized the raw points I was feeding the model still carried each object's actual position in the room baked into every coordinate, mixed in with its shape. Rotation should only depend on shape, not on where in the room the object happens to sit. I figured this was making the model's job harder than it needed to be, since it had to somehow ignore position while trying to read shape, every single time.

So I changed the model to subtract each object's own average position before the encoder even sees the points, and predict just a small offset from that average instead of the full position. Then I add the average back at the very end to get the real center.

This ended up being the biggest single improvement in the whole project, just not for the reason I expected. Center error dropped by about two thirds, 9.3cm down to 3.1cm, and 3D IoU roughly tripled. Rotation barely moved though, still around 107 degrees. So my hypothesis about rotation was only partly right. It helped the model overall, just not the specific piece I was chasing.
## The loss function, what I picked and what I tried and dropped

I compare center, dimensions, and rotation separately, then combine them into one number for training.

Center uses Smooth L1. I picked this over plain squared error because a few genuinely hard, sparse objects can throw out noisy predictions early on, and Smooth L1 doesn't let a handful of bad outliers dominate the whole batch's gradient.

Dimensions also use Smooth L1, but on the log of the size, not the raw meters. Objects vary a lot in size, and without log space the loss would barely notice a relatively large mistake on a small object.

Rotation uses Frobenius norm between the two rotation matrices, basically the numerical distance between the 9 numbers in each one. I chose this over the more "correct" geodesic distance, the true angular difference, because geodesic distance's gradient blows up near zero error, which risked destabilizing training right when it should be converging.

Final weights ended up 1.0, 1.0, 4.0. I raised rotation's weight after watching it stall in an early run.
![Loss function flow](docs/loss_flow_diagram.svg)

Once rotation still hadn't really improved even after fixing the centering issue, I went back and actually tried swapping in geodesic distance directly, using the same numerical safety trick I already had in my metrics code. Same model, same data, only that one line changed. It came out slightly worse, rotation error landed around 113 to 118 degrees instead of 101 to 108. I kept this in the code as an honest negative result instead of pretending I never tried it. It tells me the plateau isn't really about the loss function's precision.

I also tried giving the model color, not just position. Feeding it x, y, z, r, g, b per point instead of just x, y, z, hoping color might help distinguish orientation where pure geometry alone was ambiguous. That didn't help either, everything came out marginally worse, probably because I doubled the input's complexity without adding any more training examples to learn from. I left this option in the code too, off by default, since it's a real thing I tried and can explain, not something I want to hide.

## How I measured performance

I picked metrics that are actually easy for a human to read, plus one standard benchmark number.

Center error, in meters, straight line distance between predicted and true center.

Dimension error, in meters, average difference across width, height, length.

Rotation error, in degrees, the real angular difference between predicted and true orientation.

3D IoU, how much the predicted and true boxes actually overlap in volume. I computed this with random point sampling rather than exact geometry, since exact 3D IoU for arbitrarily rotated boxes needs fairly involved polyhedron math that felt too risky to get exactly right in the time I had. I documented that tradeoff directly in the code.

## Where I actually landed

Held out test set, 214 objects never used in training or validation:

Center error: 3.1cm mean, 2.1cm median
Dimension error: 4.5cm mean, 4.0cm median

Rotation error: 107.4 degrees mean, 110.9 median, scored the naive way against just the single labeled orientation. Scored fairly against the box's own 180 degree rotational symmetry, taking the best of the 4 physically equivalent orientations for each object (see the centroid section above for the full explanation): 68.2 degrees mean, versus 76.9 for a random untrained guess scored the exact same way.
3D IoU: 0.271 mean, 0.259 median


I also made side by side visualizations, predicted box in red, ground truth in green, drawn over the object's actual points. Looking at them confirms what the numbers say. Position and size line up well, but the boxes are visibly twisted relative to each other in orientation. Seeing it visually made the rotation problem a lot more real to me than the number alone did.

Two examples below, ground truth in green, prediction in red, drawn over the object's real points. Position and size line up closely in both; orientation is visibly off in both, which is the rotation limitation described above made concrete rather than just a number.

![Example 1](outputs/predictions_v2_centering/example_02_889a9fb6_obj6.png)

![Example 2](outputs/predictions_v2_centering/example_04_a0818baa_obj11.png)

## What's still weak, and what I'd try next with more time

Rotation is still the clear soft spot here, though less mysterious than it first looked. A meaningful chunk of the original 107 degree number turned out to be genuine label ambiguity, not model failure, once I accounted for the box's own rotational symmetry, the fair number is 68 degrees, about 9 degrees better than random. Two genuinely different fixes, a more exact loss and giving the model color, didn't close the remaining gap though, so there's still real room to improve beyond what the symmetry explanation accounts for. If I had more time I'd want to try farthest point sampling instead of random sampling, so the 1024 points I keep are guaranteed to spread across the object's actual edges and corners rather than relying on random luck. I'd also want to try a loss that directly accounts for the 4 fold symmetry during training, not just at evaluation time, since right now the model is still being trained against one arbitrary label even though I now know better. And more training data or a bigger model, if that were available. I kept this one intentionally small, around 84K parameters, given how much data I actually had to work with.

## One more thing I did, ONNX export

I exported the final trained model to ONNX format and checked it gives the exact same output as the original PyTorch model. I tested this at a different batch size than the one I used for export, just to make sure it actually works for any batch size and not just the one I happened to test with. The numbers matched to about 5 decimal places, well within normal floating point differences between two runtimes, not a real discrepancy.


## How to run this

Commands below use python3 and pip, matching Linux/Mac. On Windows, use python and pip instead. Any terminal works, this is not tied to a specific editor.

Install dependencies:

    pip install -r requirements.txt --break-system-packages

Note: --break-system-packages is only needed on newer Linux systems. Omit it on Windows or Mac.

Run the unit tests, verifies the geometry math against real data:

    python3 -m pytest tests/ -v

Train from scratch:

    python3 -m src.train

Evaluate the trained model on the held out test set:

    python3 -m src.evaluate

Generate the prediction vs ground truth visualizations:

    python3 -m src.visualize

Export the trained model to ONNX and verify it matches PyTorch's output:

    python3 -m src.export_onnx

Diagnostic scripts used to justify decisions, live in scripts/, not src/:

    python3 -m scripts.inspect_point_counts data/dl_challenge
    python3 -m scripts.bucket_rotation_by_cubeness
    python3 -m scripts.check_symmetry_ambiguity
    python3 -m scripts.visualize_symmetry_aware

Expects the dataset extracted at data/dl_challenge/, one folder per scene containing rgb.jpg, pc.npy, mask.npy, and bbox3d.npy. Not included in this repo, about 2.3GB.
