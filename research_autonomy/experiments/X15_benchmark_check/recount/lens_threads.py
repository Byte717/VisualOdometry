"""Import first: keeps every process at one thread."""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import cv2
cv2.setNumThreads(1)
