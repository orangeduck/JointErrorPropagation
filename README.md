# Joint Error Propagation

Repo for the code used for the [Joint Error Propagation](http://theorangeduck.com/page/joint-error-propagation) article. Built using [GenoView](https://github.com/orangeduck/GenoView).

# Usage

To try the various autoencoders on different animations download the data as bvh and add it to the resources folder. You can then edit and run the `export_transforms.py` script to export the animation data as easy-to-load binary data, and then edit `autoencoder.c` to load the set of transforms you want to try.