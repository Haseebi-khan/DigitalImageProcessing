# Where Does the Dog End? Image Segmentation, Explained with Real Photos

*Twelve ways to cut a photo into regions, ten photos, and what each method gets wrong.*

Look at a photo of a man walking a golden retriever across a dry field. You can point to the dog without thinking. A computer can't. To a program the photo is a few hundred thousand pixels of three numbers each, and nothing in those numbers says where the dog stops and the grass starts.

Segmentation is the job of drawing those lines: giving every pixel a label, so an image becomes a handful of meaningful regions instead of a grid of colours. It sits under medical imaging, self-driving cars, satellite mapping and the "portrait mode" on your phone.

To understand the methods rather than just call them, I implemented every segmentation technique from my Digital Image Processing course, most of them from scratch in NumPy, and checked each one against OpenCV, scikit-image or scikit-learn. Instead of forcing one photo through all of them, I gave each technique the kind of image it was designed for, including my own headshot. At the end, I ran every method on the same six photos to compare them fairly.

![The ten photos](figures/fig01_photos.png)
*Figure 1: The ten photos used in this article.*

## Before you compare methods, you need an answer key

Scoring a segmentation requires knowing the right answer. I didn't have hand-drawn labels, so I used a strong modern model, Mask2Former trained on the COCO dataset, to label every pixel, then checked its output by eye.

That check mattered more than I expected. My first choice of labelling model outlined the sky, mountains and grass of the dog photo perfectly and **missed the dog completely**. Mask2Former found the dog, but it has its own blind spots: COCO has no "tiger" class, so it labelled the tiger a **zebra**, and it called the hot-air balloons **kites**. The outlines were right even when the names were wrong, and for scoring regions the outlines are what count. Still, every score below means "agreement with a strong model", not ground truth.

## One threshold, two outcomes

The simplest segmentation is a single cut: every pixel brighter than T is foreground. Otsu's method picks T automatically by maximising the variance between the two groups.

![Otsu on coins and on a portrait](figures/fig02_otsu.png)
*Figure 2: Otsu's threshold on gold coins and on my headshot. Both histograms have a dark peak, but only the coins separate cleanly.*

On gold coins against black, Otsu is essentially perfect: two peaks, one valley, T = 110. My headshot's histogram looks just as friendly, with a big dark peak from the background. But that dark peak also contains my navy suit, my hair and my beard. Otsu (T = 100) keeps the face and the white shirt and throws the rest of me away with the background.

The lesson: a threshold separates *brightness*, not *objects*. It works when the object you want is the only bright (or dark) thing in the picture.

## Shadows break a global threshold

![Handwriting with shadows](figures/fig03_adaptive.png)
*Figure 3: Diagonal shadows across a handwritten page. One global threshold turns the shadows into black bands; a threshold computed per neighbourhood recovers the text.*

A single T for the whole page fails as soon as the lighting varies: Otsu turned every shadow band into solid black. Adaptive thresholding computes a separate threshold for each 31×31 neighbourhood, so every pixel is compared only with its surroundings. The shadows vanish and the handwriting comes back. This is why document scanners use it.

## Closed outlines become regions

Edge detectors like Canny find sharp changes in brightness. An edge map isn't a segmentation yet, but any *closed* outline encloses a region.

![Edge-based segmentation on balloons](figures/fig04_edges.png)
*Figure 4: Canny traces each balloon against the smooth sky. Every closed contour becomes one region.*

Hot-air balloons against a smooth sky are the ideal case: the outlines close, and the panels inside them become 20 separate regions. On busy scenes it goes the other way. On a textured field, one gap of a few pixels in an outline lets the whole field leak into the object. Edges are exact where they exist and useless where they don't.

## Watershed separates touching objects

Watershed treats an image as a landscape and floods it from chosen starting points (markers). Where water from two markers meets, it builds a dam, and the dams become the boundaries.

![Watershed on touching coins](figures/fig05_watershed_coins.png)
*Figure 5: Touching coins merge into blobs under plain connected components. Flooding the distance transform from one marker per coin cuts them apart.*

The coins show why it exists. After thresholding, the 20 coins form only 9 connected blobs, because touching coins merge. The distance transform measures how far each pixel is from the background, so every coin gets a bright peak at its centre. Flooding from those peaks split the blobs into 16 coin-shaped regions. That's not perfect, since coins stacked on top of each other in the middle still merge, but it's close to what a person would draw.

![Watershed markers](figures/fig06_watershed_markers.png)
*Figure 6: The same flooding on a street photo, starting from every local dip (15,158 regions) or only from meaningful basins (895 regions).*

Everything depends on the markers. Flooding the street photo from every tiny dip in the gradient gave 15,158 regions, which is noise, not segmentation. Keeping only the deeper basins (h-minima) cut that to 895 regions that follow the bus, the windows and the kerb. The flooding algorithm didn't change; only its starting points did.

## Colour clusters are not objects

K-means groups pixels by colour: choose k centres, assign every pixel to the nearest one, move each centre to the mean of its pixels, repeat. A Gaussian mixture model (GMM) does the same with soft, elliptical clusters, and reports for every pixel how confident it is.

![K-means and GMM](figures/fig07_kmeans_gmm.png)
*Figure 7: K-means and GMM confidence on two macaws and on my headshot.*

On the macaws, k-means with six clusters produces a striking poster, and makes the core problem obvious: the blue-and-yellow macaw's yellow chest and the scarlet macaw's red back ended up in **the same orange cluster**. Two different birds, one colour group. On my headshot, the suit got its own navy cluster, but my dark hair merged into the black background.

The GMM's confidence map adds something useful. On the macaws, 18% of pixels had less than 90% confidence, and the dark areas of the map sit exactly where feathers blend from one colour into the next. On the headshot only 3% did: studio lighting makes colour clusters crisp.

## Mean shift lets the data choose k

K-means needs you to say how many clusters exist. Mean shift doesn't. Every pixel repeatedly moves to the weighted average of its neighbours in colour space, climbing to a density peak (a mode), and pixels that reach the same peak form one segment.

![Mean shift on a tiger](figures/fig08_meanshift.png)
*Figure 8: Mean shift on a tiger in foliage. In the colour plane, pixels climb to three peaks (green leaves, pale fur and ground, orange fur) with no k given.*

On a tiger in green foliage, pixels climbed to three colour peaks on their own: leaves, pale fur and ground, and orange fur. Adding pixel position to the features gave 47 image segments. The cost is quadratic in the number of pixels, so I ran it on the GPU at one-fifth resolution; it was still the slowest classical method.

## DBSCAN calls texture noise

DBSCAN groups points that sit in dense neighbourhoods. A point with enough close neighbours is a *core* point, a point next to a core point is a *border* point, and everything else is *noise*.

![DBSCAN on a lighthouse](figures/fig09_dbscan.png)
*Figure 9: DBSCAN on a lighthouse. Smooth sky, sea and tower are dense; the rocks are sparse and become noise (black).*

In colour-plus-position space, the smooth sky, the sea and the white tower are dense. The rocks change colour every few pixels, so they are sparse. DBSCAN marked 19% of the photo as noise, almost all of it rock, without being told what texture is. My from-scratch version found the same 41 clusters and the same noise points as scikit-learn.

## Superpixels over-segment on purpose

SLIC and Felzenszwalb's graph method don't try to find objects. They break the image into hundreds of small, uniform pieces that respect boundaries: superpixels.

![Superpixels on a tiger](figures/fig10_superpixels.png)
*Figure 10: SLIC gives compact, evenly sized superpixels; Felzenszwalb gives free-form segments that follow the stripes.*

SLIC is k-means with a twist: each centre searches only a small window around itself, and distance mixes colour with position, so the cost grows linearly with image size. Felzenszwalb builds a graph of neighbouring pixels and merges regions whose internal differences are smaller than the differences between them. On a tiger in dry grass, SLIC's 405 superpixels still keep every stripe. That makes superpixels a great first step for other algorithms and, as the benchmark will show, a trap for metrics.

## A network sees only what it was trained to name

FCN and DeepLabV3 are pre-trained networks that label every pixel in one pass. DeepLabV3 adds *atrous* (dilated) convolution: the same 3×3 filter with gaps between its taps, so one layer sees a wider area with no extra weights.

![Atrous convolution](figures/fig11_atrous.png)
*Figure 11: Atrous convolution. The same 9 weights cover 3×3, 9×9 or 25×25 pixels depending on the rate.*

![DeepLabV3 on four photos](figures/fig12_deeplab.png)
*Figure 12: DeepLabV3 on four photos. It outlines people, the bus, cars, birds and the dog; everything else is "background".*

These networks were trained on the 21 PASCAL-VOC classes. Person, dog, bird, bus and car are on the list, and DeepLabV3 outlines all of them in under a second, with one clean label per object. Sky, road, buildings, mountains and trees are not on the list, so on the street photo 87% of the pixels are just "background". FCN and DeepLabV3 agreed on 99.5% of the street's pixels: different architectures, same training labels, same blind spots.

**A network's accuracy is bounded by its label space.** It can't segment what it was never taught to name.

## Segmentation you use every day

![Background replacement](figures/fig13_background.png)
*Figure 13: DeepLabV3's person probability used as a soft mask, to replace the background or blur it like a phone's portrait mode.*

One person mask is all it takes to replace the backdrop of a headshot or fake a shallow depth of field. Using the network's probability instead of a hard yes/no gives soft edges. It also shows the limit: the mask is coarse around hair, which leaves a faint halo against the new background. Real portrait-mode pipelines add a dedicated matting step for exactly that.

## U-Net learns a scene from one photo

U-Net is an encoder-decoder with skip connections: the encoder compresses the image to capture *what* is there, the decoder expands it back to recover *where*, and the skip connections carry fine detail across. I built a small one (1.9M parameters) and trained it from scratch on the dog photo alone.

![U-Net on an unseen photo](figures/fig14_unet.png)
*Figure 14: U-Net trained on one labelled photo and tested on a different photo from the same shoot, where the man and the dog are much smaller.*

On a second photo it had never seen, with the man and the dog far smaller, it reached 96.7% pixel accuracy after about two minutes of training on an entry-level GPU. Its mistakes are telling: it painted a few patches of sunlit mountainside as "person". One photo teaches a network the scene, not the world.

## Scoring twelve methods on six photos

Finally, I ran every method on the same six photos and scored them against the reference labels.

![Benchmark grid](figures/fig15_benchmark_grid.png)
*Figure 15: Four of the benchmark photos: the reference, then Otsu, k-means, SLIC and DeepLabV3, each coloured by the reference class its segments mostly cover.*

![Benchmark heatmap](figures/fig16_benchmark_heatmap.png)
*Figure 16: mIoU for every method on every photo, sorted by the mean.*

Clustering and superpixel methods output unnamed segments, so to score them I gave each segment the class that covers most of its pixels. That's fair to boundaries and generous to everything else: the more segments a method produces, the higher it can score. SLIC topped the table with a mean mIoU of 0.85 using around 400 segments per photo, without knowing what a dog is.

DeepLabV3's row tells the opposite story. On my headshot and on the macaws it scored 0.98 and 0.99 with just two labels. On the lighthouse (0.15) and the tiger (0.09), almost nothing in the scene is in its vocabulary. Its average of 0.49 hides two completely different behaviours. On the objects alone (Dice for people, animals and vehicles), FCN and DeepLabV3 reach 0.94 and 0.92, close to SLIC (0.97) and watershed (0.95), with two or three labels instead of hundreds of segments. Always read a benchmark per image, and next to the segment count.

![Runtime](figures/fig17_runtime.png)
*Figure 17: Median runtime per photo.*

Speed spans almost four orders of magnitude. A plain threshold takes about a millisecond and Otsu 8, while mean shift takes about 9 seconds. The networks, at 0.5–0.6 seconds on a GPU, sit in the middle, faster than most of the classical clustering methods.

## Gotchas I hit along the way

- **My first U-Net scored 47% on the unseen photo** and painted large parts of the sky and field as "person". A cosine learning-rate schedule brought it to 93%; brightness jitter and square-root class weights did the rest. The training loop mattered as much as the architecture.
- **The answer key needed checking too.** One strong model missed the dog entirely; the one I kept calls a tiger a zebra.
- **My watershed disagreed with scikit-image on 14% of pixels** until I broke ties in its priority queue first-in-first-out, as the reference does. Now they agree on 99% of the street photo.
- **Two correct EM implementations disagreed on a third of the pixels.** Mixture models have many local optima; starting both from the same k-means centres brought agreement to 95–97%. Initialisation is part of the algorithm.
- **My SLIC crashed on the street photo.** As cluster centres drift, a few border pixels can end up outside every search window and stay unlabelled. Handing them to the nearest labelled neighbour fixed it.
- **A plain threshold looked nine times slower than Otsu.** The first OpenCV call after the GPU model ran cost about 70 ms instead of under 1 ms, and the threshold always happened to run first. One untimed warm-up call fixed the measurement.
- **Nine classes, eight colours.** My first comparison figure silently reused a colour, so "building" looked like "person". The largest classes now get their own colour and the rest fold into a grey "other".
- **Dice and F1 are the same number for a binary mask.** Reporting both is one piece of evidence, not two.

## Key takeaways

- Segmentation asks two questions: *where are the boundaries* and *what is each region*. Classical methods answer the first; only learned models answer the second.
- Match the method to the image: Otsu for two-tone scenes, adaptive thresholds for uneven light, watershed for touching objects, clustering for colour-coded scenes.
- Thresholds and colour clusters fail whenever two objects share a colour, and in real photos they often do.
- Watershed is only as good as its markers; edges are only as good as their gaps.
- Mean shift and DBSCAN let the data pick the number of segments, and DBSCAN flags texture as noise for free.
- Superpixels are a building block, not an answer. High scores from hundreds of tiny segments measure boundary quality, not understanding.
- A pre-trained network is excellent inside its label space and blind outside it. A small U-Net can learn a new scene from a single labelled photo if you get the training details right.

The full notebook, with every method implemented and every figure above, is on my GitHub: [add link]. What segmentation problem are you working on, and which of these methods would you reach for first? Comment your thoughts below.

*Photo credits: headshot by the author; all other photos from Unsplash. Gold coins by Zlaťáky.cz, handwriting by Micah Boswell, hot-air balloons by Jesse Gardner, macaws by David Clode, tigers by Mike Marrah and Kartik Iyer, lighthouse by Tyler Maddigan, street by Teddy O, man and dog by Michael Halladay.*
