# Compute the pixel size in micrometers per pixel.

With a TIFF image input use the ReadTIFF.py script to read the image, compute projections, detect dips, and calculate distances between dips.
- Run with an input TIFF and real dip-to-dip distance in micrometers:
  `python ReadTIFF.py 19052026_NONAME001.TIF 4000.0`
  or `python ReadTIFF.py 19052026_NONAME001.TIF --dip-distance-um 4000.0`
- Set the X/Y index cuts:
  `python ReadTIFF.py 19052026_NONAME001.TIF 5000.0 --x-range 1650:2800 --y-range 300:1000`
- Set the dip-finding parameters:
  `python ReadTIFF.py 19052026_NONAME001.TIF 5000.0 --dip-prominence 50 --dip-distance 75`

Recommended procedure:
1. Run the code the first time with the default arguments.
2. Look at the output plots to understand the useful X/Y cuts and whether the detected dips are correct.
3. Run again with updated `--x-range`, `--y-range`, `--dip-prominence`, and `--dip-distance` values.
4. Check the new output plots and repeat until the selected region and dip detection are satisfactory.

when using a .mid you should use the checkPhoto.py script instead.
