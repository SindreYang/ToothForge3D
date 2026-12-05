"""Z-only alignment shared by data preparation and future inference."""
import numpy as np
from src.crown_frame import _points, _margin_center, get_crown_direction


def get_z_only_frame(margin_line, preparation_points, *, roll=0.0):
    line=_points(margin_line,"margin_line")
    prep=_points(preparation_points,"preparation_points")
    origin=_margin_center(line)
    z=get_crown_direction(line,prep)
    # Choose a numerical basis, not an anatomical orientation.
    seed=np.eye(3)[np.argmin(np.abs(z))]
    x=seed-z*np.dot(seed,z)
    x/=np.linalg.norm(x)
    y=np.cross(z,x)
    c,s=np.cos(roll),np.sin(roll)
    frame=np.column_stack((c*x+s*y,-s*x+c*y,z))
    transform=np.eye(4);transform[:3,:3]=frame.T
    transform[:3,3]=-frame.T@origin
    return origin,frame,transform
