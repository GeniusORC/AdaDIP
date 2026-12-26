# Revision analysis and figures

The numbered directories correspond to Supplementary Software 2–12. The root contains Software 1. Use the manuscript's separately supplied Source_Data.zip and individual PDFs, including supplementary figures from the LaTeX archive. No patient records are included. Keep restricted data outside the checkout.

From the repository root, install requirements.txt into a virtual environment and install Poppler. Use Arial and the macOS Matplotlib backend for the reference rendering. With the reference files together in a directory:

    python study/12/render.py /path/to/reference/Source_Data.zip output
    python study/verify.py /path/to/reference output

Use a new output directory. The verification checks reference hashes, extracted text and rendered pixels. Font and backend differences can change pixels. Figure 1 uses study/12/design/globalmap.py, including the GB and LU callouts. See study/12/00_Index.txt for input mappings. Natural Earth map attribution is in study/12/design/map_source.txt.

For raw analyses, use the corresponding supplementary archive instructions and support files, replacing its scripts with those from the numbered directory. Set ADADIP_DATA to the authorized inputs. The archived protocols use different historical figure numbers. Do not publish provider extracts.
