import navigation_utilities
import skilled_reaching_calibration
import skilled_reaching_io
import reconstruct_3d_optitrack
import sr_visualization
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from datetime import datetime
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix, hstack, csr_matrix, vstack
import plot_utilities
import crop_videos
import os
import csv
import numpy as np
import copy
import time
import random
import cv2
from cv2 import aruco
import glob
from tqdm import trange
import computer_vision_basics as cvb
import skilled_reaching_io
from boards import CharucoBoard, Checkerboard, merge_rows, extract_points, extract_rtvecs
from cameras import Camera, CameraGroup
from utils import load_pose2d_fnames, get_initial_extrinsics, make_M, get_rtvec, get_connections, fullpickle2h5
from anipose_utils import match_dlc_points_from_all_views
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from random import randint
from pprint import pprint
import pandas as pd
import matplotlib
matplotlib.use('TKAgg')

def calibrate_2sided_mirror_charuco(calibration_vid,
                                    cam_intrinsics,
                                    cam_names,
                                    parent_directories,
                                    session_row,
                                    calibration_pickle_name,
                                    board_thickness=6.0,   # in mm
                                    mirrors=['L', 'R'],
                                    F4=np.diag([-1.0, 1.0, 1.0, 1.0])):

    if os.path.exists(calibration_pickle_name):
        calibration_data = pd.read_pickle(calibration_pickle_name)
        cgroup = calibration_data['cgroup']
        if 'cgroup_3view' in calibration_data.keys():
            # overlay_rows_on_calibration_video(calibration_data, full_calib_vid_name, board)
            cgroup = calibration_data['cgroup_3view']

            # if ('cgroup_3view' in calibration_data.keys()) and ('cgroup_dlc' not in calibration_data.keys()):
                # check to see if there is deeplabcut point identification for this session
                # skilled_reaching_calibration.refine_calibration_from_deeplabcut(calibration_pickle_name, parent_directories)
            return cgroup, None

    else:
        cgroup = CameraGroup.from_names(cam_names, fisheye=False)
        for camera in cgroup.cameras:
            camera.set_camera_matrix(cam_intrinsics['mtx'])
            camera.set_distortions([np.zeros(5)])

            calibration_data = {'cam_intrinsics': cam_intrinsics,
                                'cgroup': cgroup,
                                'session_row': session_row,
                                'scale_factors': np.zeros(2),
                                'F': None,
                                'E': None,
                                'intrinsics_initialized': True,
                                'estimated_poses': False,
                                'extrinsics_initialized': False,
                                'bundle_adjust_completed': False}
        mirror_board_left, mirror_board_right = skilled_reaching_calibration.mirror_2sidedboards_from_df(session_row)
        # mirror_boards = {'left': mirror_board_left, 'right': mirror_board_right}
        mirror_boards = {'A': mirror_board_left, 'B': mirror_board_right}

        calib_images = read_calibration_frames(calibration_vid)

        frames = [detect_frame(img, mirror_boards, session_row, mirrors=mirrors) for img in calib_images]
        frames = [f for f in frames if len(f) >= 2]

        m0 = {}
        K = cam_intrinsics['mtx']
        dist = cam_intrinsics['dist']
        for v in mirrors:
            m0[v], err = init_mirror(frames, v, K, dist, F4=F4)
            print(v, "init reflection-consistency error (deg):", np.median(err))

        square_size = mirror_boards['A'].board.getSquareLength()
        Sx, Sy = mirror_boards['A'].board.getChessboardSize()
        T_AB0 = make_T_AB_prior(square_size, board_thickness, Sx, Sy, flip='lr', W=None, H=None, ax=0.0, ay=0.0, bx=0.0,
                                by=0.0)  # mechanical prior from earlier: R = diag(-1,1,-1), t = [4*SQ, 0, d]
        model = make_T_AB_model("inplane", board_thickness, Sx, Sy, square_size, flip="lr")

        # --- Stage 1: plane-only mirrors, fixed intrinsics ---
        T_AB1, planes1, rms1, sol1, fr1, _ = mirror_bundle_adjust(
            frames, K, dist, T_AB0, m0, model,
            extra_views=(), max_nfev=300)
        print("stage 1 RMS:", rms1)

        # --- Stage 2: same frames, add per-mirror scale + offset ---
        nq = model[2]
        sL = fit_mirror_extended(fr1, sol1, model, "L", K, dist, mirrors=mirrors, fit_scale=True, fit_offset=True)
        sR = fit_mirror_extended(fr1, sol1, model, "R", K, dist, mirrors=mirrors, fit_scale=True, fit_offset=True)

        x_alt = np.r_[sol1.x, sL.x[3:6], sR.x[3:6]]  # extras: s, du, dv for L then R
        x_alt[nq:nq + 3] = sL.x[:3]  # L plane from the fixed-pose fit
        x_alt[nq + 3:nq + 6] = sR.x[:3]  # R plane from the fixed-pose fit

        T_AB2b, planes2b, rms2b, sol2b, fr2b, extras2b = mirror_bundle_adjust(
            fr1, K, dist, T_AB1, m_from(planes1), model,
            extra_views=mirrors, x_init=x_alt,
            max_init_px=np.inf, max_nfev=500,
            tr_options={"atol": 1e-10, "btol": 1e-10})

        print(sol2b.message)
        print("stage 2b RMS:", rms2b)
        print("cost: stage 2 =", sol2.cost, " stage 2b =", sol2b.cost)
        for v, (s, du, dv) in extras2b.items():
            print(f"{v}: s={s:.5f}, du={du:.2f}, dv={dv:.2f}")



        x_init = np.r_[sol1.x, np.tile([1.0, 0.0, 0.0], len(mirrors))]
        T_AB2, planes2, rms2, sol2, fr2, extras2 = mirror_bundle_adjust(
            fr1, K, dist, T_AB1, m_from(planes1), model,
            extra_views=mirrors, x_init=x_init,
            max_init_px=np.inf, max_nfev=300)
        print("stage 2 RMS:", rms2)
        for v, (s, du, dv) in extras2.items():
            print(f"{v}: s={s:.5f}, du={du:.2f}, dv={dv:.2f}")
        extra_param_report(sol2, mirrors, len(sol2.x) - 3 * len(mirrors), nq=model[2])

        # --- Stage 3: prune genuine outliers, final solve ---
        clean = prune_corners(fr2, sol2, thresh_px=3.0, n_prior=3 * len(mirrors)) # must skip the last 3*len(MIRRORS) prior entries
        T_ABf, planesf, rmsf, solf, frf, extrasf = mirror_bundle_adjust(
            clean, K, dist, T_AB2, m_from(planes2), model,
            extra_views=MIRRORS, loss="linear",
            tr_options={"atol": 1e-12, "btol": 1e-12},
            max_init_px=np.inf, max_nfev=200)
        print("final RMS:", rmsf, "\nextras:", extrasf)


        # # --- Warm-start check: does a second solve still move the parameters? ---
        # s1 = summarize_solution(T_AB, planes)
        #
        # T_AB2, planes2, rms2, sol2, fr2 = mirror_bundle_adjust(
        #     frames_used, K, dist, T_AB, m_from(planes), model,
        #     x_init=sol.x, max_init_px=np.inf, max_nfev=300)
        #
        # s2 = summarize_solution(T_AB2, planes2)
        # for k in s1:
        #     print(f"{k:>10}: {np.round(s1[k], 4)}  ->  {np.round(s2[k], 4)}")
        # ang = {v: np.degrees(np.arccos(np.clip(planes[v][0] @ planes2[v][0], -1, 1)))
        #        for v in planes}
        # print("mirror normal change (deg):", ang)

        if 'all_rows' not in calibration_data.keys():
            all_rows = get_rows_cropped_2sided_vids(calibration_vid, cam_intrinsics, mirror_boards, parent_directories, cgroup, session_row)

        merged = merge_rows(all_rows, cam_names=cam_names)

        # cap = cv2.VideoCapture(calibration_vid)
        # ret, f = cap.read()
        # fig = plt.figure()
        # ax = fig.add_subplot()
        # ax.imshow(f, cmap='gray')
        # for v in merged[0]:
        #     ax.scatter(merged[0][v]['corners_distorted'][:,0], merged[0][v]['corners_distorted'][:,1])
        #     for ii, id in enumerate(merged[0][v]['ids']):
        #         plt.text(merged[0][v]['corners_distorted'][ii, 0], merged[0][v]['corners_distorted'][ii, 1], '{:d}'.format(id[0]))
        #     pass

        # m0 = {}
        # for v in mirrors:
        #     m0[v], err = init_mirror(merged, v, cam_intrinsics['mtx'], cam_intrinsics['dist'])
        #     print(v, "init reflection-consistency error (deg):", np.median(err))

        square_size = mirror_boards['left'].board.getSquareLength()
        Sx, Sy = mirror_boards['left'].board.getChessboardSize()
        T_AB0 = make_T_AB_prior(square_size, board_thickness, Sx, Sy, flip='lr', W=None, H=None, ax=0.0, ay=0.0, bx=0.0, by=0.0)  # mechanical prior from earlier: R = diag(-1,1,-1), t = [4*SQ, 0, d]
        model = make_T_AB_model("inplane", board_thickness, Sx, Sy, square_size, flip="lr")
        T_AB, planes, rms, sol = mirror_bundle_adjust(merged, cam_intrinsics['mtx'], cam_intrinsics['dist'], T_AB0, m0, model)

        NAMES = {"C": "dir", "L": "lm", "R": "rm"}   # match your video names
        cams = [
            make_anipose_camera(NAMES["C"], K, dist, ROIS["C"]),
            make_anipose_camera(NAMES["L"], K, dist, ROIS["L"], planes_f["L"]),
            make_anipose_camera(NAMES["R"], K, dist, ROIS["R"], planes_f["R"]),
        ]
        # cgroup = CameraGroup(cams)
        # cgroup.dump("calibration.toml")

            # for i, (row, cam) in enumerate(zip(all_rows, cgroup.cameras)):
            #     # need to make sure the cameras are in the right order; this should have been checked in the code above
            #     all_rows[i] = checkerboard_estimate_pose_rows(cam, row, mirror_board)
            # calibration_data['all_rows'] = all_rows
            # skilled_reaching_io.write_pickle(calibration_pickle_name, calibration_data)

    cgroup, error = calibrate_mirror_views(current_cropped_calibration_vids,
                                                                        cam_intrinsics, mirror_board, cam_names,
                                                                        parent_directories, session_row,
                                                                        calibration_pickle_name, is2sided=is2sided,
                                                                        full_calib_vid_name=full_calib_vid_name)


def fit_mirror_extended(frames_used, sol, model, view, K, dist, mirrors=("L", "R"),
                        fit_scale=True, fit_offset=True):
    pack, unpack, nq = model
    x = sol.x
    T_AB = unpack(x[:nq])
    k = mirrors.index(view)
    m0 = x[nq + 3*k: nq + 3*k + 3]
    off = nq + 3 * len(mirrors)

    Xs, UVs = [], []
    for i, f in enumerate(frames_used):
        if view not in f:
            continue
        side, obj, uv = f[view]
        T_CA = T_from_p(x[off + 6*i: off + 6*i + 6])
        T_CS = T_CA if side == "A" else T_CA @ T_AB
        Xs.append((T_CS[:3, :3] @ obj.T + T_CS[:3, 3:]).T)
        UVs.append(uv)
    X, UV = np.vstack(Xs), np.vstack(UVs)

    def res(q):
        D = reflection(q[:3])
        s = q[3] if fit_scale else 1.0
        du, dv = (q[4], q[5]) if fit_offset else (0.0, 0.0)
        Ks = K.copy(); Ks[0, 0] *= s; Ks[1, 1] *= s
        Xc = (D[:3, :3] @ X.T + D[:3, 3:]).T
        return (project_cam(Xc, Ks, dist) + [du, dv] - UV).ravel()

    q0 = np.r_[m0, 1.0, 0.0, 0.0]
    r0 = res(q0)
    s = least_squares(res, q0, loss="huber", f_scale=1.0, x_scale="jac")
    print(f"{view} (scale={fit_scale}, offset={fit_offset}): "
          f"RMS {np.sqrt(np.mean(r0**2)):.3f} -> {np.sqrt(np.mean(s.fun**2)):.3f} px | "
          f"scale {s.x[3]:.4f}, offset ({s.x[4]:.2f}, {s.x[5]:.2f}) px, "
          f"d {np.linalg.norm(s.x[:3]):.1f} mm")
    return s


def extra_param_report(sol, extra_views, e_off, mirrors=("L", "R"), nq=3):
    J = sol.jac.toarray() if hasattr(sol.jac, "toarray") else sol.jac
    n_prior = 3 * len(extra_views)
    dof = max(len(sol.fun) - n_prior - len(sol.x), 1)
    sigma2 = np.sum(sol.fun[:-n_prior] ** 2) / dof        # reprojection noise variance
    cov = np.linalg.pinv(J.T @ J) * sigma2
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    for k, v in enumerate(extra_views):
        j = e_off + 3 * k
        mi = nq + 3 * mirrors.index(v)                    # this mirror's plane params
        print(f"{v}: s = {sol.x[j]:.5f} ± {sd[j]:.5f}, "
              f"du = {sol.x[j+1]:.1f} ± {sd[j+1]:.1f} px, "
              f"dv = {sol.x[j+2]:.1f} ± {sd[j+2]:.1f} px")
        print(f"   max |corr| of du with plane params: "
              f"{np.abs(corr[j+1, mi:mi+3]).max():.3f}")


def fit_general_mirror(frames_used, sol, model, view="L", mirrors=("L", "R")):
    """
    frames_used, sol: a MATCHING pair from the same mirror_bundle_adjust call.
    Refits one mirror view with a general 6-DOF reflected transform,
    holding all board poses and A_T_B fixed at the solution.
    """
    pack, unpack, nq = model
    x = sol.x
    T_AB = unpack(x[:nq])
    k = mirrors.index(view)
    D0 = reflection(x[nq + 3*k: nq + 3*k + 3])
    off = nq + 3 * len(mirrors)

    # Board corners in the real-camera frame, for every frame where this view saw a face
    Xs, UVs = [], []
    for i, f in enumerate(frames_used):
        if view not in f:
            continue
        side, obj, uv = f[view]
        T_CA = T_from_p(x[off + 6*i: off + 6*i + 6])
        T_CS = T_CA if side == "A" else T_CA @ T_AB
        Xs.append((T_CS[:3, :3] @ obj.T + T_CS[:3, 3:]).T)
        UVs.append(uv)
    X, UV = np.vstack(Xs), np.vstack(UVs)

    def res(q):
        E = T_from_p(q) @ F4                 # proper rigid transform times a flip
        Xc = (E[:3, :3] @ X.T + E[:3, 3:]).T
        return (project_cam(Xc, K, dist) - UV).ravel()

    q0 = p_from_T(D0 @ F4)                  # start exactly at the plane solution
    r_plane = res(q0)
    s = least_squares(res, q0, loss="huber", f_scale=1.0)

    rms_plane = np.sqrt(np.mean(r_plane**2))
    rms_gen = np.sqrt(np.mean(s.fun**2))
    med_plane = np.median(np.linalg.norm(r_plane.reshape(-1, 2), axis=1))
    med_gen = np.median(np.linalg.norm(s.fun.reshape(-1, 2), axis=1))

    # How far is the best general transform from a pure reflection?
    E = T_from_p(s.x) @ F4
    w = np.linalg.eigvalsh((E[:3, :3] + E[:3, :3].T) / 2)

    print(f"{view}: {len(UV)} corners")
    print(f"  plane   RMS {rms_plane:.3f} px, median corner error {med_plane:.3f} px")
    print(f"  general RMS {rms_gen:.3f} px, median corner error {med_gen:.3f} px")
    print(f"  symmetric-part eigenvalues (pure reflection = -1, 1, 1): {np.round(w, 4)}")
    return s


def prune_corners(frames_used, sol, thresh_px=3.0, n_prior=0):
    fun = sol.fun[:len(sol.fun) - n_prior] if n_prior else sol.fun
    r = fun.reshape(-1, 2)
    err = np.linalg.norm(r, axis=1)
    out, idx = [], 0
    total, dropped = {}, {}
    for f in frames_used:
        g = {}
        for v, (side, obj, uv) in f.items():
            n = len(obj)
            ok = err[idx:idx + n] < thresh_px
            idx += n
            total[v] = total.get(v, 0) + n
            dropped[v] = dropped.get(v, 0) + int((~ok).sum())
            if ok.sum() >= 6 and well_spread(obj[ok]):
                g[v] = (side, obj[ok], uv[ok])
        if len(g) >= 2:
            out.append(g)
    assert idx == len(err), "frames and sol don't match"
    for v in total:
        print(f"{v}: dropped {dropped[v]} / {total[v]} corners "
              f"({100 * dropped[v] / total[v]:.1f}%)")
    print(f"{len(out)} / {len(frames_used)} frames remain")
    return out


def virtual_camera(n, d):
    H = np.eye(3) - 2 * np.outer(n, n)
    T = np.eye(4)
    T[:3, :3] = H @ np.diag([-1.0, 1.0, 1.0])
    T[:3, 3] = 2 * d * n
    return T            # C_T_V for the flipped-crop virtual camera


Fc = np.diag([-1.0, 1.0, 1.0])

def make_anipose_camera(name, K, dist, roi, plane=None):
    """
    name : camera name; must match what anipose parses from your video filenames
    roi  : (x0, y0, w, h) of the coordinates your 2D keypoints are in
           (use (0, 0, W, H) if keypoints are in full-frame coordinates)
    plane: None for the direct view, or (n, d) for a mirror
    """
    x0, y0, w, h = roi
    Kc = np.array(K, float).copy()
    Kc[0, 2] -= x0
    Kc[1, 2] -= y0
    dc = np.ravel(dist).astype(float).copy()

    if plane is None:
        R, t = np.eye(3), np.zeros(3)
    else:
        n, d = plane
        n = np.asarray(n, float)
        H = np.eye(3) - 2 * np.outer(n, n)
        R = Fc @ H
        t = Fc @ (2 * d * n)
        Kc[0, 0] *= -1          # fx -> -fx
        Kc[0, 1] *= -1          # skew (normally 0)
        dc[3] *= -1             # p2 -> -p2

    rvec = cv2.Rodrigues(R)[0].ravel()
    return Camera(name=name, size=(w, h), matrix=Kc, dist=dc, rvec=rvec, tvec=t)


def read_calibration_frames(calibration_vid):
    calib_images = []
    cap = cv2.VideoCapture(calibration_vid)
    ret = True
    while ret:
        ret, img = cap.read()
        if ret:
            gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            calib_images.append(gray_image)
    cap.release()

    return calib_images


def detect_frame(img, boards, session_row, mirrors=('L', 'R')):
    out = {}
    ROIS = {"L": (session_row['lm_left'].values[0],
                  session_row['lm_top'].values[0],
                  session_row['lm_right'].values[0] - session_row['lm_left'].values[0],
                  session_row['lm_bottom'].values[0] - session_row['lm_top'].values[0]),
            "C": (session_row['dir_left'].values[0],
                  session_row['dir_top'].values[0],
                  session_row['dir_right'].values[0] - session_row['dir_left'].values[0],
                  session_row['dir_bottom'].values[0] - session_row['dir_top'].values[0]),
            "R": (session_row['rm_left'].values[0],
                  session_row['rm_top'].values[0],
                  session_row['rm_right'].values[0] - session_row['rm_left'].values[0],
                  session_row['rm_bottom'].values[0] - session_row['rm_top'].values[0])
            }
    for v in ROIS:
        r = detect_view(img, v, boards, ROIS, mirrors=mirrors)
        if r:
            out[v] = r
    return out


def well_spread(obj, min_ratio=0.2):
    """Reject near-collinear corner sets using the ratio of principal extents."""
    P = obj[:, :2] - obj[:, :2].mean(axis=0)
    s = np.linalg.svd(P, compute_uv=False)
    return len(s) == 2 and s[1] / s[0] >= min_ratio


def detect_charuco(gray, board, min_corners=8):
    det = cv2.aruco.CharucoDetector(board.board)
    ch_corners, ch_ids, _, _ = det.detectBoard(gray)
    if ch_ids is None or len(ch_ids) < min_corners:
        return None
    obj, img = board.board.matchImagePoints(ch_corners, ch_ids)
    obj, img = obj.reshape(-1, 3), img.reshape(-1, 2)
    if not well_spread(obj):
        return None
    return obj, img


# def detect_charuco(gray, board, min_corners=10):
#     det = cv2.aruco.CharucoDetector(board.board)
#     ch_corners, ch_ids, _, _ = det.detectBoard(gray)
#     if ch_ids is None or len(ch_ids) < min_corners:
#         return None
#     obj, img = board.board.matchImagePoints(ch_corners, ch_ids)
#     return obj.reshape(-1, 3), img.reshape(-1, 2)

def detect_view(img, view, boards, ROIS, mirrors=('L', 'R')):
    """Returns (side, obj_pts, img_pts_FULL_IMAGE) or None."""
    x0, y0, w, h = ROIS[view]
    crop = img[y0:y0+h, x0:x0+w]
    if view in mirrors:
        crop = cv2.flip(crop, 1)
    best = None
    for side, board in boards.items():
        r = detect_charuco(crop, board)
        if r and (best is None or len(r[0]) > len(best[1])):
            best = (side, *r)
    if best is None:
        return None
    side, obj, uv = best
    uv = uv.copy()
    if view in mirrors:
        uv[:, 0] = (w - 1) - uv[:, 0]      # undo flip
    uv[:, 0] += x0
    uv[:, 1] += y0
    return side, obj, uv                    # full-image coordinates


def merged2frames(merged):
    '''
    convenience function to convert anipose-style merged list to UMClaude-suggested frames list
    :param merged: merged list from anipose, which contains dictionaries:
        'dir', 'lm', 'rm'
        each of these is a dictionary:
            'framenum' - integer with video frame number
            'side' - string with "left" or "right"
            'corners_distorted' - n x 2 array with the distorted charuco corner locations from the original video
            'ids' - corner ids for the charuco corners (NOT the markers)
            'obj_points' - object points; n x 3 array with object points in the plane of the charuco board (z = 0 for all)
            'corners' - undistorted corner points; n x 1 x 2 array
            'filled' - still not clear what this is for anipose - maybe interpolated corners?; n x 1 x 2 array
    :return:
        frames - list dictionaries suggested by UMClaude for 2-sided charuco calibration
            keys: "C", "L", "R"
            frames[i][view] is a tuple (side, obj_pts, img_pts)
                side - "A" or "B" where A or B is the charuco board seen in that view (A is left, B is right in merged)
                obj_pts - object points, n x 3 array
                img_pts - image points, n x 2 array; pixel coordinates in the ORIGINAL, UNFLIPPED, AND STILL DISTORTED image
    '''
    frames = []
    for merged_row in merged:
        frame_num = merged_row[next(iter(merged_row))]
        f['C'] = ()

    pass

def make_T_AB_prior(SQ, thickness, SX=4, SY=6, flip="lr",
                    W=None, H=None, ax=0.0, ay=0.0, bx=0.0, by=0.0):
    """
    Mechanical prior for A_T_B (maps side-B board coords into side-A board coords).
    All lengths in meters. W, H = block width/height (default: pattern fills block).
    flip = "lr" (turned about vertical axis) or "tb" (turned about horizontal axis).
    """
    W = SX * SQ if W is None else W
    H = SY * SQ if H is None else H
    T = np.eye(4)
    if flip == "lr":
        T[:3, :3] = np.diag([-1.0, 1.0, -1.0])
        T[:3, 3] = [W - bx - ax, by - ay, thickness]
    elif flip == "tb":
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = [bx - ax, H - by - ay, thickness]
    else:
        raise ValueError("flip must be 'lr' or 'tb'")
    return T


def make_T_AB_model(mode, thickness, SX, SY, SQ, flip="lr"):
    """
    Returns (pack, unpack, n_params) for A_T_B.
      pack(T)   -> parameter vector q (for initialization)
      unpack(q) -> 4x4 A_T_B
    thickness: print surface to print surface, meters (held fixed)
    """
    R0 = np.diag([-1.0, 1.0, -1.0]) if flip == "lr" else np.diag([1.0, -1.0, -1.0])
    c_B = np.array([SX * SQ / 2, SY * SQ / 2, 0.0])     # side-B pattern center

    def unpack(q):
        T = np.eye(4)
        if mode == "inplane":
            theta, tx, ty = q
            T[:3, :3] = R0 @ Rz(theta)
            T[:3, 3] = [tx, ty, thickness]
        elif mode == "tilt":
            R = R0 @ Rot.from_rotvec(q[:3]).as_matrix()
            tx, ty = q[3:5]
            tz = thickness - (R @ c_B)[2]       # B's center sits exactly at z = thickness
            T[:3, :3] = R
            T[:3, 3] = [tx, ty, tz]
        elif mode == "free":
            T[:3, :3] = Rot.from_rotvec(q[:3]).as_matrix()
            T[:3, 3] = q[3:6]
        else:
            raise ValueError(mode)
        return T

    def pack(T):
        dR = R0.T @ T[:3, :3]
        if mode == "inplane":
            theta = np.arctan2(dR[1, 0], dR[0, 0])   # keep only the in-plane component
            return np.array([theta, T[0, 3], T[1, 3]])
        if mode == "tilt":
            return np.r_[Rot.from_matrix(dR).as_rotvec(), T[0, 3], T[1, 3]]
        return np.r_[Rot.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]

    n = {"inplane": 3, "tilt": 5, "free": 6}[mode]
    return pack, unpack, n


def to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.ravel(tvec)
    return T

def pnp(obj, uv, K, dist):
    ok, r, t = cv2.solvePnP(obj, uv, K, dist)
    return to_T(r, t) if ok else None

def pnp_mirror(obj, uv, K, dist):
    """Returns G = D @ C_T_side @ F (a proper rigid transform)."""
    obj_m = obj * np.array([-1.0, 1.0, 1.0])
    return pnp(obj_m, uv, K, dist)

def reflection(m):
    d = np.linalg.norm(m)
    n = m / d
    D = np.eye(4)
    D[:3, :3] = np.eye(3) - 2.0 * np.outer(n, n)
    D[:3, 3] = 2.0 * d * n
    return D


def init_mirror(frames, view, K, dist, F4=np.diag([-1.0, 1.0, 1.0, 1.0])):
    ms, rot_err = [], []
    for f in frames:
        if "C" in f and view in f and f["C"][0] == f[view][0]:
            T_CS = pnp(f["C"][1], f["C"][2], K, dist)
            G = pnp_mirror(f[view][1], f[view][2], K, dist)
            if T_CS is None or G is None:
                continue
            D = G @ F4 @ np.linalg.inv(T_CS)
            m = 0.5 * D[:3, 3]
            ms.append(m)
            # diagnostic: does D's rotation look like a true reflection?
            n = m / np.linalg.norm(m)
            H = np.eye(3) - 2 * np.outer(n, n)
            rot_err.append(np.degrees(Rot.from_matrix(D[:3, :3] @ H).magnitude()))
    return np.median(ms, axis=0), np.array(rot_err)


# def init_mirror_merged(frames, view, K, dist, dir_view='dir', F4=np.diag([-1.0, 1.0, 1.0, 1.0])):
#     '''
#
#     :param frames:
#     :param view:
#     :param K:
#     :param dist:
#     :param dir_view:
#     :param F4: F4 Is a 4×4 Reflection That Flips the Board's x Axis
#     :return:
#     '''
#     ms, rot_err = [], []
#     for f in frames:
#         if dir_view in f and view in f and f[dir_view]['side'] == f[view]['side']:
#             T_CS = pnp(f[dir_view]['obj_points'], f[dir_view]['corners_distorted'], K, dist)
#             G = pnp_mirror(f[view]['obj_points'], f[view]['corners_distorted'], K, dist)
#             if T_CS is None or G is None:
#                 continue
#             D = G @ F4 @ np.linalg.inv(T_CS)
#             m = 0.5 * D[:3, 3]
#             ms.append(m)
#             # diagnostic: does D's rotation look like a true reflection?
#             n = m / np.linalg.norm(m)
#             H = np.eye(3) - 2 * np.outer(n, n)
#             rot_err.append(np.degrees(Rot.from_matrix(D[:3, :3] @ H).magnitude()))
#     return np.median(ms, axis=0), np.array(rot_err)


def T_from_p(p): return to_T(p[:3], p[3:6])
def p_from_T(T): return np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]]

def project_cam(Xc, K, dist):
    uv, _ = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1, 2)

def init_board_pose(f, T_AB, m, K, dist, F4=np.diag([-1.0, 1.0, 1.0, 1.0])):
    """C_T_A for one frame, from whichever view is available."""
    for v, (side, obj, uv) in f.items():
        if v == "C":
            T_CS = pnp(obj, uv, K, dist)
        else:
            G = pnp_mirror(obj, uv, K, dist)
            T_CS = None if G is None else reflection(m[v]) @ G @ F4
        if T_CS is not None:
            return T_CS if side == "A" else T_CS @ np.linalg.inv(T_AB)
    return None


def init_board_pose_old(f, T_AB, m, K, dist, dir_view='dir', F4=np.diag([-1.0, 1.0, 1.0, 1.0])):
    """C_T_A for one frame, from whichever view is available."""
    for v in f.keys():
        side = f[v]['side']
        obj = f[v]['obj_points']
        uv = f[v]['corners_distorted']
        if v == dir_view:
            T_CS = pnp(obj, uv, K, dist)
        else:
            G = pnp_mirror(obj, uv, K, dist)
            T_CS = None if G is None else reflection(m[v]) @ G @ F4
        if T_CS is not None:
            return T_CS if side == "left" else T_CS @ np.linalg.inv(T_AB)
    return None


def pnp_all(obj, uv, K, dist):
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj.astype(np.float64), uv.astype(np.float64), K, dist,
        flags=cv2.SOLVEPNP_IPPE)
    return [to_T(r, t) for r, t in zip(rvecs, tvecs)]

def frame_rms(f, T_CA, T_AB, D, K, dist):
    errs = []
    for v, (side, obj, uv) in f.items():
        T = D[v] @ (T_CA if side == "A" else T_CA @ T_AB)
        Xc = (T[:3, :3] @ obj.T + T[:3, 3:]).T
        errs.append(project_cam(Xc, K, dist) - uv)
    return np.sqrt(np.mean(np.concatenate(errs) ** 2))


def init_board_pose_best(f, T_AB, m, K, dist, mirrors=("L", "R"), F4=np.diag([-1.0, 1.0, 1.0, 1.0])):
    D = {"C": np.eye(4), **{v: reflection(m[v]) for v in mirrors}}
    best_e, best_T = np.inf, None
    for v, (side, obj, uv) in f.items():
        if v == "C":
            cands = pnp_all(obj, uv, K, dist)
        else:
            cands = [reflection(m[v]) @ G @ F4
                     for G in pnp_all(obj * np.array([-1.0, 1.0, 1.0]), uv, K, dist)]
        for T_CS in cands:
            T_CA = T_CS if side == "A" else T_CS @ np.linalg.inv(T_AB)
            e = frame_rms(f, T_CA, T_AB, D, K, dist)
            if e < best_e:
                best_e, best_T = e, T_CA
    return best_T, best_e


def self_consistency(frames, K, dist):
    stats = {}
    for f in frames:
        for v, (side, obj, uv) in f.items():
            P = obj if v == "C" else obj * np.array([-1.0, 1.0, 1.0])
            T = pnp(P, uv, K, dist)
            if T is None:
                continue
            Xc = (T[:3, :3] @ P.T + T[:3, 3:]).T
            e = np.sqrt(np.mean((project_cam(Xc, K, dist) - uv) ** 2))
            stats.setdefault(v, []).append(e)
    for v, e in sorted(stats.items()):
        e = np.array(e)
        print(f"{v}: n={len(e):4d}  median={np.median(e):.2f}  "
              f"95%={np.percentile(e, 95):.2f}  max={e.max():.2f} px")


def mirror_bundle_adjust(frames, K, dist, T_AB0, m0, T_AB_model,
                         mirrors=("L", "R"), loss="huber", f_scale=1.0,
                         verbose=2, print_every=25, max_nfev=None,
                         max_init_px=15.0, tr_solver='lsmr',
                         x_init=None, tr_options=None, extra_views=("L", "R"),
                         sigma_s=0.02, sigma_o=20.0,
                         F4=np.diag([-1.0, 1.0, 1.0, 1.0])):

    mirrors = tuple(mirrors)
    extra_views = tuple(extra_views)
    pack, unpack, nq = T_AB_model
    nM = len(mirrors)
    nE = 3 * len(extra_views)

    # ---------- initialization of board poses ----------
    T_AB0c = unpack(pack(T_AB0))
    inits = [init_board_pose_best(f, T_AB0c, m0, K, dist, mirrors, F4=F4) for f in frames]
    keep = [i for i, (T, e) in enumerate(inits) if T is not None and e < max_init_px]
    print(f"kept {len(keep)} / {len(frames)} frames (init RMS < {max_init_px} px)")
    frames = [frames[i] for i in keep]
    T_CA0 = [inits[i][0] for i in keep]

    # ---------- parameter vector layout ----------
    # [ A_T_B (nq) | mirror planes (3*nM) | board poses (6*nF) | extras (3*len(extra_views)) ]
    off = nq + 3 * nM  # start of board poses
    x0 = np.concatenate([pack(T_AB0c)]
                        + [m0[v] for v in mirrors]
                        + [p_from_T(T) for T in T_CA0]
                        + [np.tile([1.0, 0.0, 0.0], len(extra_views))])
    e_off = len(x0) - nE                                 # start of extras (s, du, dv per view)

    if x_init is not None:
        if len(x_init) != len(x0):
            raise ValueError(f"x_init has {len(x_init)} params, expected {len(x0)}")
        x0 = np.asarray(x_init, float).copy()

    obs = [{v: (s, np.c_[o, np.ones(len(o))].T, uv) for v, (s, o, uv) in f.items()}
           for f in frames]

    # ---------- per-view intrinsics (defined BEFORE residuals) ----------
    def view_cam(x, v):
        if v in extra_views:
            j = e_off + 3 * extra_views.index(v)
            s, du, dv = x[j:j + 3]
            Kv = K.copy()
            Kv[0, 0] *= s
            Kv[1, 1] *= s
            return Kv, np.array([du, dv])
        return K, np.zeros(2)

    # ---------- residual function ----------
    def residuals(x):
        T_AB = unpack(x[:nq])
        D = {"C": np.eye(4)}
        for k, v in enumerate(mirrors):
            D[v] = reflection(x[nq + 3*k: nq + 3*k + 3])
        res = []
        for i, f in enumerate(obs):
            T_CA = T_from_p(x[off + 6*i: off + 6*i + 6])
            for v, (side, Ph, uv) in f.items():
                T_CS = T_CA if side == "A" else T_CA @ T_AB
                Xc = (D[v] @ T_CS @ Ph)[:3].T
                Kv, o = view_cam(x, v)                                  # <-- HERE
                res.append((project_cam(Xc, Kv, dist) + o - uv).ravel())  # <-- HERE
        for k, v in enumerate(extra_views):                             # weak priors
            j = e_off + 3 * k
            s, du, dv = x[j:j + 3]
            res.append(np.array([(s - 1.0) / sigma_s, du / sigma_o, dv / sigma_o]))
        return np.concatenate(res)

    # ---------- sparsity pattern ----------
    A = build_sparsity(obs, nq, mirrors)                 # reprojection rows x non-extra params
    if nE:
        E = lil_matrix((A.shape[0], nE), dtype=int)      # extras columns for reprojection rows
        row = 0
        for f in obs:
            for v, (side, Ph, _) in f.items():
                n = 2 * Ph.shape[1]
                if v in extra_views:
                    j = 3 * extra_views.index(v)
                    E[row:row + n, j:j + 3] = 1
                row += n
        A = hstack([A.tocsr(), E.tocsr()])
        P = lil_matrix((nE, A.shape[1]), dtype=int)      # prior rows
        for j in range(nE):
            P[j, e_off + j] = 1
        A = vstack([A, P.tocsr()]).tolil()

    # ---------- solve ----------
    fun = Progress(residuals, every=print_every)
    t0 = time.perf_counter()
    sol = least_squares(fun, x0, jac_sparsity=A, tr_solver="lsmr",
                        tr_options=tr_options or {},
                        loss=loss, f_scale=f_scale, x_scale="jac",
                        ftol=1e-6, verbose=verbose, max_nfev=max_nfev)
    print(f"done in {time.perf_counter() - t0:.1f} s, status: {sol.message}")

    # ---------- unpack results ----------
    T_AB = unpack(sol.x[:nq])
    planes = {}
    for k, v in enumerate(mirrors):
        m = sol.x[nq + 3*k: nq + 3*k + 3]
        planes[v] = (m / np.linalg.norm(m), np.linalg.norm(m))
    extras = {v: sol.x[e_off + 3*k: e_off + 3*k + 3] for k, v in enumerate(extra_views)}

    # per-view RMS, excluding the prior residuals at the end
    r = sol.fun[:len(sol.fun) - nE].reshape(-1, 2)
    idx, per_view = 0, {v: [] for v in ("C",) + mirrors}
    for f in obs:
        for v, (_, Ph, _) in f.items():
            n = Ph.shape[1]
            per_view[v].append(r[idx:idx + n]); idx += n
    rms = {v: float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
           for v, e in per_view.items() if e}

    return T_AB, planes, rms, sol, frames, extras


def m_from(planes):
    """Convert {view: (n, d)} back into the {view: m} form the solver uses."""
    return {v: n * d for v, (n, d) in planes.items()}

def summarize_solution(T_AB, planes):
    th = np.degrees(np.arctan2(T_AB[1, 0], -T_AB[0, 0]))
    out = {"theta_deg": th, "tx_mm": T_AB[0, 3], "ty_mm": T_AB[1, 3]}
    for v, (n, d) in planes.items():
        out[f"{v}_d_mm"] = d
        out[f"{v}_n"] = n
    return out


class Progress:
    def __init__(self, fun, every=25):
        self.fun, self.every = fun, every
        self.n, self.t0, self.best = 0, time.perf_counter(), np.inf

    def __call__(self, x):
        r = self.fun(x)
        self.n += 1
        rms = np.sqrt(np.mean(r**2))
        self.best = min(self.best, rms)
        if self.n == 1 or self.n % self.every == 0:
            print(f"  eval {self.n:6d} | {time.perf_counter()-self.t0:7.1f} s | "
                  f"RMS {rms:8.3f} px | best {self.best:8.3f} px", flush=True)
        return r

def build_sparsity(obs, nq, mirrors):
    nM = len(mirrors)
    off = nq + 3 * nM
    n_res = sum(2 * Ph.shape[1] for f in obs for (_, Ph, _) in f.values())
    n_par = off + 6 * len(obs)
    A = lil_matrix((n_res, n_par), dtype=int)
    row = 0
    for i, f in enumerate(obs):                  # same order as residuals()
        for v, (side, Ph, _) in f.items():
            rows = slice(row, row + 2 * Ph.shape[1])
            if side == "B":
                A[rows, :nq] = 1
            if v in mirrors:
                k = mirrors.index(v)
                A[rows, nq + 3*k: nq + 3*k + 3] = 1
            A[rows, off + 6*i: off + 6*i + 6] = 1
            row += 2 * Ph.shape[1]
    return A


# def mirror_bundle_adjust_old(frames, K, dist, T_AB0, m0, T_AB_model, mirrors=("lm", "rm"), loss="huber", f_scale=1.0,
#                          verbose=2, print_every=25, max_nfev=None):
#     pack, unpack, nq = T_AB_model
#     mirrors = tuple(mirrors)
#
#     T_AB0c = unpack(pack(T_AB0))
#     T_CA0 = [init_board_pose_best(f, T_AB0c, m0, K, dist) for f in frames]
#     keep = [i for i, T in enumerate(T_CA0) if T is not None]
#     frames = [frames[i] for i in keep]
#     T_CA0 = [T_CA0[i] for i in keep]
#
#     nM = len(mirrors)
#     x0 = np.concatenate([pack(T_AB0c)]                       # <--
#                         + [m0[v] for v in mirrors]
#                         + [p_from_T(T) for T in T_CA0])
#
#     # homogeneous object points, precomputed
#     obs = []
#     for f in frames:
#         views = list(f.keys())
#         new_row = {v: (f[v]['side'], np.c_[f[v]['obj_points'], np.ones(len(f[v]['obj_points']))].T, f[v]['corners_distorted']) for v in views}
#         obs.append(new_row)
#     # below is what AI suggested; above is adjusted for anipose formatting
#     # obs = [{v: (s, np.c_[o, np.ones(len(o))].T, uv) for v, (s, o, uv) in f.items()}
#     #        for f in frames]
#
#     def residuals(x, dir_view='dir'):
#         T_AB = unpack(x[:nq])
#         D = {dir_view: np.eye(4)}
#         for k, v in enumerate(mirrors):
#             D[v] = reflection(x[nq + 3*k: nq + 3*k + 3])
#         off = nq + 3 * nM
#         res = []
#         for i, f in enumerate(obs):
#             T_CA = T_from_p(x[off + 6*i: off + 6*i + 6])
#             for v, (side, Ph, uv) in f.items():
#                 T_CS = T_CA if side == "A" else T_CA @ T_AB
#                 Xc = (D[v] @ T_CS @ Ph)[:3].T
#                 res.append((project_cam(Xc, K, dist) - uv).ravel())
#         return np.concatenate(res)
#
#     diagnose(residuals, x0, len(frames))
#     sol = least_squares(residuals, x0, loss="huber", f_scale=1.0, x_scale="jac", verbose=2)
#
#     T_AB = unpack(sol.x[:nq])
#     planes = {}
#     for k, v in enumerate(mirrors):
#         m = sol.x[nq + 3*k: nq + 3*k + 3]
#         planes[v] = (m / np.linalg.norm(m), np.linalg.norm(m))
#
#     # per-view RMS
#     r = sol.fun.reshape(-1, 2)
#     idx, per_view = 0, {v: [] for v in ("C",) + tuple(mirrors)}
#     for f in obs:
#         for v, (_, Ph, _) in f.items():
#             n = Ph.shape[1]
#             per_view[v].append(r[idx: idx + n]); idx += n
#     rms = {v: float(np.sqrt(np.mean(np.concatenate(e)**2))) for v, e in per_view.items() if e}
#     return T_AB, planes, rms, sol


def diagnose(residuals, x0, n_frames):
    t = time.perf_counter()
    r0 = residuals(x0)
    t_eval = time.perf_counter() - t
    n_par, n_res = len(x0), len(r0)
    print(f"frames: {n_frames}, params: {n_par}, residuals: {n_res}")
    print(f"one residual evaluation: {t_eval*1000:.1f} ms")
    print(f"dense FD Jacobian ≈ {n_par} evals ≈ {n_par*t_eval:.1f} s per iteration")
    print(f"initial RMS: {np.sqrt(np.mean(r0**2)):.2f} px, "
          f"max |r|: {np.abs(r0).max():.1f} px")
    return r0


def Rz(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def refine_calibration_from_deeplabcut(calibration_pickle_name, parent_directories, min_conf=0.99):
    expt = os.path.basename(parent_directories['videos_parent'])
    session_metadata_xlsx_path = os.path.join(parent_directories['videos_root_folder'], 'SR_{}_video_session_metadata.xlsx'.format(expt))
    calibration_metadata_df = skilled_reaching_io.read_session_metadata_xlsx(session_metadata_xlsx_path)
    cropped_sessions_path_list = navigation_utilities.find_sessions_with_calibration_files(calibration_metadata_df, calibration_pickle_name, parent_directories)
    calibration_data = pd.read_pickle(calibration_pickle_name)
    cams = calibration_data['cgroup'].get_names()

    for cropped_session_path in cropped_sessions_path_list:
        h5_list = []
        pickle_list = []
        cropped_session_name = os.path.basename(cropped_session_path)
        name_parts = cropped_session_name.split('_')
        session_metadata = {'ratID': name_parts[0], 'date': datetime.strptime(name_parts[1], '%Y%m%d')}
        for cam_name in cams:
            cam_folder_name = os.path.join(cropped_session_path, '_'.join((cropped_session_name, cam_name)))
            # test_h5_name = navigation_utilities.test_dlc_h5_name_from_session_metadata(session_metadata, cam_name, filtered=filtered)
            test_pickle_name = navigation_utilities.test_dlc_pickle_name_from_session_metadata(session_metadata,
                                                                                               cam_name)
            test_pickle_name = os.path.join(cam_folder_name, test_pickle_name)
            new_pickle_list = glob.glob(test_pickle_name)

            if new_pickle_list:
                # if _full.pickle files were found in this folder
                cam_h5s = []
                for fpickle in new_pickle_list:
                    # is there already a corresponding .h5 file?
                    h5_out_name = fpickle.split('_full.pickle')[0] + '.h5'
                    if not os.path.exists(h5_out_name):
                        fullpickle2h5(fpickle, h5_out_name, num_outputs=1)
                    cam_h5s.append(h5_out_name)
            # new_h5_list = glob.glob(os.path.join(cam_folder_name, h5_out_name))
            h5_list.append(cam_h5s)
        h5_metadata = navigation_utilities.parse_dlc_output_h5_name(h5_list[0][0])
        new_cgroup_name = '_'.join((h5_metadata['ratID'],
                            h5_metadata['triggertime'].strftime('%Y%m%d'),
                            'ses{:02d}'.format(h5_metadata['session_num']),
                            'cgroup'))
        # if new_cgroup_name in calibration_data.keys():
        #     continue
        # calibration_data = refine_calibration(calibration_data, h5_list, parent_directories, min_conf=0.99)
        skilled_reaching_io.write_pickle(calibration_pickle_name, calibration_data)


def refine_calibration(calibration_data, h5_list, parent_directories, min_conf=0.99, verbose=True):
    '''

    :param calibration_data:
    :param h5_list: list of lists of dlc output (.h5) files containing dlc output
    :return:
    '''
    h5_metadata = navigation_utilities.parse_dlc_output_h5_name(h5_list[0][0])
    print('refining calibration for {}, {}, session {:d}'.format(h5_metadata['ratID'], h5_metadata['triggertime'].strftime('%m/%d/%Y'), h5_metadata['session_num']))

    if 'cgroup_3view' in calibration_data.keys():
        cgroup = copy.deepcopy(calibration_data['cgroup_3view'])
    else:
        cgroup = copy.deepcopy(calibration_data['cgroup'])
    cam_names = cgroup.get_names()
    calibration_data['original_cgroup'] = copy.deepcopy(cgroup)

    imgp = match_dlc_points_from_all_views(h5_list, cam_names, calibration_data, parent_directories, min_conf=min_conf)

    # do the fundamental and essential matrices need to be recalculated?
    # imgp_dict ={cam_name: imgp[i_cam] for i_cam, cam_name in enumerate(cam_names)}
    # cam_intrinsics = calibration_data['cam_intrinsics']
    # E, F, rot, t = mirror_stereo_cal(imgp_dict, cam_intrinsics, view_names=cam_names)
    # error = cgroup.bundle_adjust_iter_fixed_dist(imgp, extra=None, verbose=verbose)
    # error = cgroup.bundle_adjust_iter_fixed_intrinsics(imgp, undistort=False, extra=None, verbose=verbose)
    error = cgroup.bundle_adjust_iter_fixed_intrinsics_and_cam0(imgp, undistort=False, extra=None, verbose=verbose)

    # cgroup was modified by the bundle_adjust_iter_fixed_intrinsics function
    cgroup_name = '_'.join((h5_metadata['ratID'],
                            h5_metadata['triggertime'].strftime('%Y%m%d'),
                            'ses{:02d}'.format(h5_metadata['session_num']),
                            'cgroup'))
    calibration_data[cgroup_name] = cgroup
    cgroup_error_name = '_'.join((h5_metadata['ratID'],
                            h5_metadata['triggertime'].strftime('%Y%m%d'),
                            'ses{:02d}'.format(h5_metadata['session_num']),
                            'cgroup_error'))
    calibration_data[cgroup_error_name] = error

    return calibration_data


def calibration_metadata_from_df(session_metadata, calibration_metadata_df):
    '''

    :param session_metadata: dictionary with keys 'time' and 'boxnum'
    :param calibration_metadata_df: dataframe with columns 'nrows', 'ncols', 'date', 'box_num', 'calib_type'
        calib_type can be 'chessboard'
    :return:
    '''

    calibration_metadata = {'nrows': 0,
                            'ncols': 0,
                            'square_length': 0,
                            'marker_length': 0,
                            'board_type': 'none'}

    session_row = calibration_metadata_df[(calibration_metadata_df['box_num'] == session_metadata['boxnum']) &
                                          (calibration_metadata_df['date'] == session_metadata['time'].date())]

    if len(session_row) == 1:
        try:
            calibration_metadata['nrows'] = int(session_row['nrows'].values[0])
        except:
            pass
        calibration_metadata['ncols'] = int(session_row['ncols'].values[0])
        calibration_metadata['square_length'] = session_row['square_length'].values[0]
        calibration_metadata['marker_length'] = session_row['marker_length'].values[0]
        calibration_metadata['board_type'] = session_row['calib_type'].values[0]
    elif len(session_num) > 1:
        print('ambiguous session metadata')
    elif len(session_num) == 0:
        print('no calibration metadata for this session')

    return calibration_metadata


def anipose_calibrate_3d(vid_list, cam_names, calibration_metadata, manual_verify=False):
    '''

    :param vid_list:
    :param calibration_metadata: dictionary with the following keys:
        'nrows' - number of rows in the chessboard/charuco board
        'ncols' - number of columns in the chessboard/charuco board
        'square_length' - length of each chessboard square (usually in mm)
        'marker_length' - length of each Aruco marker (usually in mm - should be same units as square_length for sure)
        'calib_type' - 'chessboard' or 'charuco'
    :return:
    '''

    calibration_path, _ = os.path.split(vid_list[0])


    cal_name = '_'.join(['calibration',
                         'box{:02d}'.format(calibration_metadata['boxnum']),
                         '{}.toml'.format(calibration_metdata['time'].strftime('%Y%m%d-%H-%M-%S'))])
    cal_name = os.path.join(calibration_path, cal_name)

    if calibration_metadata['board_type'].lower() in ['chessboard', 'checkerboard']:
        board = Checkerboard(calibration_metadata['nrows'], calibration_metadata['ncols'], square_length=calibration_metadata['square_length'], manually_verify=manual_verify)
    elif calibration_metadata['board_type'].lower() in ['charuco']:
        board = CharucoBoard(calibration_metadata['nrows'], calibration_metadata['ncols'],
                             square_length=calibration_metadata['square_length'], marker_length=calibration_metadata['marker_length'], manually_verify=manual_verify)

    ncams = len(vid_list)
    cgroup = CameraGroup.from_names(cam_names)

    # weird thing about anipose - they want a list of lists of videos (i.e., vid_list = [[vid1], [vid2], vid3], ...],
    # NOT vid_list = [vid1, vid2, vid3,...]
    if isinstance(vid_list[0], str):
        vid_list = [[vid_name] for vid_name in vid_list]
    cgroup.calibrate_videos(vid_list, board)

    cgroup.dump(cal_name)

    pass



def refine_optitrack_calibration_from_dlc(session_metadata, parent_directories, min_conf2match=0.98):

    # find the folder containing cropped videos and dlc pickle files for this session
    session_folder, cam_folders = navigation_utilities.find_cropped_session_folder(session_metadata, parent_directories)
    cal_data_parent = parent_directories['cal_data_parent']

    # find the nearest calibration file based on chessboard calibration
    # find the closest calibration data file
    metadata_keys = session_metadata.keys()
    test_datetime_keys = ['trialtime', 'date', 'time']
    for test_key in test_datetime_keys:
        if test_key in metadata_keys:
            session_datetime = session_metadata[test_key]
    cal_file = navigation_utilities.find_optitrack_calibration_data_name(cal_data_parent, session_datetime, max_days_to_look_back=5, basename='calibrationdata')
    cal_data = skilled_reaching_io.read_pickle(cal_file)

    # collect matched dlc points
    _, session_foldername = os.path.split(session_folder)
    test_name = session_foldername + '_*_full.pickle'
    cam_pickles = [glob.glob(os.path.join(cf, test_name)) for cf in cam_folders]

    matched_points, matched_conf, cam01_pickle_files = collect_matched_dlc_points(cam_pickles, parent_directories)

    # matched_points should be a list of pairs of arrays of matched points

    all_pts, all_conf, valid_pts_bool = trialpts2allpts(matched_points, matched_conf, min_conf2match)
    valid_pts = [cam_pts[valid_pts_bool, :] for cam_pts in all_pts]

    # collect_cam_undistorted_points(valid_pts, cal_data)
    stereo_ud, stereo_ud_norm = collect_cam_undistorted_points(valid_pts, cal_data)

    # matched_points is a num_trials x 2 list of lists. matched_points[i_cam]
    # recal_E, E_mask = cv2.findEssentialMat(stereo_ud[0], stereo_ud[1], cal_data['mtx'][0], None,
    #                                  cal_data['mtx'][1], None, cv2.FM_RANSAC, 0.999, 0.1)
    #
    # # convert E_mask into a boolean vector for indexing
    # inlier_idx = np.squeeze(E_mask) != 0
    #
    # inliers = [np.squeeze(cam_val_pts[inlier_idx, :]) for cam_val_pts in stereo_ud]

    # calculate R and T based on the recalibrated essential matrix
    # select 2000 points at random for chirality check (using all the points takes a really long time)
    # num_pts = np.shape(stereo_ud[0])[0]
    # pt_idx = np.random.randint(0, num_pts, 2000)
    # _, R_from_E, T_Eunit, ffm_msk = cv2.recoverPose(E, stereo_ud[0][pt_idx, :], stereo_ud[1][pt_idx, :],
    #                                                 cal_data['mtx'][0])
    # _, R_from_E_recal, T_Eunit_recal, rp_msk = cv2.recoverPose(recal_E, inliers[0], inliers[1],
    #                                                 cal_data['mtx'][0])
    #
    # R1, R2, T = cv2.decomposeEssentialMat(recal_E)
    #
    dist = np.zeros((1,5))
    # _, E_in, R_in, T_in, msk = cv2.recoverPose(inliers[0], inliers[1], cal_data['mtx'][0], dist, cal_data['mtx'][1], dist,
    #                                            method=cv2.FM_RANSAC, prob=0.999, threshold=0.1)
    _, E_in, R_in, T_in, msk = cv2.recoverPose(stereo_ud[0], stereo_ud[1], cal_data['mtx'][0], dist, cal_data['mtx'][1], dist,
                                               method=cv2.FM_RANSAC, prob=0.999, threshold=0.1)

    # matched_unnorm = []
    # for i_cam in range(2):
    #     pts_ud = cv2.undistortPoints(valid_pts[i_cam], cal_data['mtx'][i_cam], cal_data['dist'][i_cam])
    #     pts_un = cvb.unnormalize_points(pts_ud, cal_data['mtx'][i_cam])
    #     matched_unnorm.append(pts_un)
    #
    # F, F_mask = cv2.findFundamentalMat(matched_unnorm[0], matched_unnorm[1], cv2.FM_RANSAC, 0.1, 0.999)

    # F_from_E = np.linalg.inv(cal_data['mtx'][1].T) @ E @ np.linalg.inv(cal_data['mtx'][0])
    # E_from_F = cal_data['mtx'][1].T @ F @ cal_data['mtx'][0]

    # test that matched points are in the right place, and the F gives epipolar lines that look good
    # fig, axs = plt.subplots(nrows=1, ncols=2)
    # trial_idx = 0
    # i_frame = 10
    # cam_pickle_files = navigation_utilities.find_other_optitrack_pickles(cam01_pickle_files[trial_idx], parent_directories)
    # cam_meta_files = [pickle_file.replace('full.pickle', 'meta.pickle') for pickle_file in cam_pickle_files]
    # dlc_metadata = [skilled_reaching_io.read_pickle(cam_meta_file) for cam_meta_file in cam_meta_files]
    # im_size = []
    # for i_cam in range(2):
    #     pickle_metadata = navigation_utilities.parse_dlc_output_pickle_name_optitrack(cam_pickle_files[i_cam])
    #
    #     im_size.append(sr_visualization.overlay_pts_on_original_frame(matched_points[trial_idx][i_cam][i_frame], matched_conf[trial_idx][i_cam][i_frame, :], pickle_metadata, dlc_metadata[i_cam], i_frame, cal_data, parent_directories,
    #                                   axs[i_cam], plot_undistorted=True, frame_pts_already_undistorted=False, min_conf=min_conf2match))
    # for i_cam in range(2):
    #     plot_point_bool = matched_conf[trial_idx][i_cam][i_frame, :] > min_conf2match
    #     bodyparts = dlc_metadata[i_cam]['data']['DLC-model-config file']['all_joints_names']
    #     sr_visualization.F(matched_points[trial_idx][i_cam][i_frame], 1 + i_cam, F_from_E, im_size[i_cam], bodyparts, plot_point_bool, axs[1-i_cam], lwidth=0.5,
    #                                linestyle='-')
    #
    # plt.show()

    return E_in, R_in, T_in


def collect_cam_undistorted_points(distorted_pts, cal_data):
    # todo: WORKING HERE... return undistorted points given distorted points
    # make this work whether distorted_pts is a list of single frame distorted points or one large array of distorted points

    # convert to normalized coordinates for pose recovery
    mtx = cal_data['mtx']
    dist = cal_data['dist']

    pts_ud_norm = []
    pts_ud = []
    stereo_ud_norm_for_T = []
    stereo_ud_for_T = []
    for i_cam in range(2):
        pts = np.array(distorted_pts[i_cam])

        if np.ndim(pts) == 2:
            # pts is an n x 2 array, convert directly to undistorted points
            pts_ud_norm.append(cv2.undistortPoints(pts, mtx[i_cam], dist[i_cam]))
            pts_ud.append(cvb.unnormalize_points(pts_ud_norm[i_cam], mtx[i_cam]))
        else:
            # need to clean this up at some points to undistort points on a per-frame basis
            framepts_ud_norm = [cv2.undistortPoints(frame_pts, mtx[i_cam], dist[i_cam]) for frame_pts in pts]
            framepts_ud = [cvb.unnormalize_points(fpts_ud_norm, mtx[i_cam]) for fpts_ud_norm in framepts_ud_norm]
            num_frames = np.shape(framepts_ud)[0]
            pts_per_frame = np.shape(framepts_ud)[1]
            pts_r = np.reshape(pts, (-1, 2))
            pts_ud_norm = cv2.undistortPoints(pts_r, mtx[i_cam], cal_data['dist'][i_cam])
            pts_ud = cvb.unnormalize_points(pts_ud_norm, mtx[i_cam])
            stereo_ud_norm.append(pts_ud_norm)
            stereo_ud.append(pts_ud)
            stereo_ud_norm_for_T.append(framepts_ud_norm)

        # for i_frame, fpts in enumerate(framepts_ud):
        #     framepts_ud[i_frame] = np.reshape(fpts, (pts_per_frame, 1, 2))
        # stereo_ud_for_T.append(framepts_ud)

    return pts_ud, pts_ud_norm
    # select 2000 points at random for chirality check (using all the points takes a really long time)
    # num_pts = np.shape(pts_ud)[0]
    # pt_idx = np.random.randint(0, num_pts, 2000)
    # _, R_from_E, T_Eunit, ffm_msk = cv2.recoverPose(E, stereo_ud[0][pt_idx, :], stereo_ud[1][pt_idx, :],
    #                                                 cal_data['mtx'][0])
    # _, R_from_F, T_Funit, ffm_msk = cv2.recoverPose(E_from_F, stereo_ud[0][pt_idx, :], stereo_ud[1][pt_idx, :],
    #                                                 cal_data['mtx'][0])
    # _, R_norm, T_norm_unit, ffm_msk = cv2.recoverPose(E_norm, stereo_ud_norm[0][pt_idx, :],
    #                                                   stereo_ud_norm[1][pt_idx, :],
    #                                                   np.identity(3))
    # norm_mtx = [np.identity(3) for i_cam in range(2)]
    # T_norm = estimate_T_from_ffm(stereo_objpoints, stereo_ud_norm_for_T, im_size, norm_mtx, R_norm)
    # T_from_E = estimate_T_from_ffm(stereo_objpoints, stereo_ud_for_T, im_size, mtx, R_from_E)
    # T_from_F = estimate_T_from_ffm(stereo_objpoints, stereo_ud_for_T, im_size, mtx, R_from_F)

def collect_matched_dlc_points(cam_pickles, parent_directories, num_trials_to_match=5):

    num_cams = len(cam_pickles)
    num_trials = len(cam_pickles[0])
    trial_idx_to_match = random.sample(range(num_trials), num_trials_to_match)

    #todo: pick num_trials_to_match trials at random for point-matching
    matched_dlc_points = []
    matched_dlc_conf = []
    cam01_names = []
    for trial_idx in trial_idx_to_match:
        cam01_pickle = cam_pickles[0][trial_idx]
        cam01_folder, cam01_pickle_name = os.path.split(cam01_pickle)
        print('matching points for {}'.format(cam01_pickle_name))

        cam_pickle_files, both_files_exist = navigation_utilities.find_other_optitrack_pickles(cam01_pickle, parent_directories)

        if not both_files_exist:
            continue
        # cam_pickle_files = []
        # # find corresponding pickle file for camera 2
        # session_folder, _ = os.path.split(cam01_folder)
        # cam01_pickle_stem = cam01_pickle_name[:cam01_pickle_name.find('cam01') + 5]
        # cam02_pickle_stem = cam01_pickle_stem.replace('cam01', 'cam02')
        #
        # cam02_pickle = [c02_pickle for c02_pickle in cam_pickles[1] if cam02_pickle_stem in c02_pickle]
        #
        # # cam02_file_list = glob.glob(os.path.join(view_directories[1], cam02_pickle_stem + '*full.pickle'))
        # if len(cam02_pickle) == 1:
        #     cam02_pickle = cam02_pickle[0]
        #     cam_pickle_files.append(cam01_pickle)
        #     cam_pickle_files.append(cam02_pickle)
        # else:
        #     print('no matching camera 2 file for {}'.format(cam01_file))
        #     continue

        cam01_names.append(cam_pickle_files[0])

        pickle_metadata = [navigation_utilities.parse_dlc_output_pickle_name_optitrack(pickle_name) for pickle_name in cam_pickle_files]

        # read in pickle data from both files
        single_trial_dlc_output = [skilled_reaching_io.read_pickle(pickle_name) for pickle_name in cam_pickle_files]
        cam_meta_files = [pickle_file.replace('full.pickle', 'meta.pickle') for pickle_file in cam_pickle_files]
        dlc_metadata = [skilled_reaching_io.read_pickle(cam_meta_file) for cam_meta_file in cam_meta_files]

        matched_trial_pts, matched_pts_conf = match_trial_points(single_trial_dlc_output, pickle_metadata, dlc_metadata)

        matched_dlc_points.append(matched_trial_pts)
        matched_dlc_conf.append(matched_pts_conf)

        # if 'matched_dlc_points' in locals():
        #     matched_dlc_points = [np.vstack(matched_dlc_points[i_cam], matched_trial_pts[i_cam]) for i_cam in
        #                           range(num_cams)]
        # else:
        #     matched_dlc_points = matched_trial_pts

    # matched_dlc_points is a list containing num_trials_to_match 2-element lists (one for each camera) of
    # num_frames x num_joints x 2 arrays containing matched points from the two videos
    # matched_dlc_conf is a list containing num_trials_to_match lists of 2-element lists (one for each camera) of
    # num_frames x num_joints arrays containing confidence levels
    # cam01_names is a num_trials_to_match element list of pickle file names from which dlc points were extracted
    return matched_dlc_points, matched_dlc_conf, cam01_names
    '''
    findEssentialMat or findFundamentalMat need matched points in the two images; arrays are points 
    '''
    # for i_cam, pickle_name in enumerate(cam_pickle_files):
    #     single_trial_dlc.append(skilled_reaching_io.read_pickle(pickle_name))

    # pickle_metadata.append(navigation_utilities.parse_dlc_output_pickle_name_optitrack(cam02_file))


def trialpts2allpts(trials_pts, trials_conf, min_conf):
    '''
    take points from all frames for a trial and concatenate them into a single array for stereo calibration
    :param trials_pts:
    :param trials_conf:
    :param min_conf:
    :return:
    '''

    num_trials = len(trials_pts)
    num_cams = np.shape(trials_pts[0])[0]
    frames_per_trial = [[] for ii in range(num_cams)]
    for i_cam in range(num_cams):
        frames_per_trial[i_cam].append([np.shape(trials_pts[i_trial][i_cam])[0] for i_trial in range(num_trials)])
    frame_per_trial = np.squeeze(np.array(frames_per_trial))
    frame_per_trial = frame_per_trial.T
    # num_joints = np.shape(trials_pts[0][0])[1]

    all_pts = [[] for ii in range(num_cams)]
    all_conf = [[] for ii in range(num_cams)]
    for i_trial in range(num_trials):
        if num_trials == 1:
            current_frames_to_match = min(frame_per_trial)
        else:
            current_frames_to_match = min(frame_per_trial[i_trial, :])
        for i_cam in range(num_cams):
            if i_trial == 0:
                all_pts[i_cam] = np.reshape(trials_pts[i_trial][i_cam][:current_frames_to_match, :, :], (-1, 2))
                all_conf[i_cam] = np.reshape(trials_conf[i_trial][i_cam][:current_frames_to_match], (-1))
            else:
                all_pts[i_cam] = np.vstack((all_pts[i_cam], np.reshape(trials_pts[i_trial][i_cam][:current_frames_to_match, :], (-1, 2))))
                all_conf[i_cam] = np.hstack((all_conf[i_cam], np.reshape(trials_conf[i_trial][i_cam][:current_frames_to_match], (-1))))

    all_conf = np.array(all_conf).T   #np.hstack((all_conf[0].T, all_conf[0].T))


    # only consider points where confidence > threshold for both cameras
    valid_pts_bool = (all_conf > min_conf).all(axis=1)

    return all_pts, all_conf, valid_pts_bool


def match_trial_points(dlc_output, pickle_metadata, dlc_metadata, min_conf=0.98):

    if len(dlc_output) != len(pickle_metadata):
        print('each camera view does not have a .pickle file')
        return

    num_cams = len(dlc_output)

    pts_wrt_orig_img, dlc_conf = reconstruct_3d_optitrack.rotate_translate_optitrack_points(dlc_output, pickle_metadata, dlc_metadata)

    # now have all the identified points moved back into the original coordinate systems that the checkerboards were
    # identified in, and confidence levels. pts_wrt_orig_img is an array (num_frames x num_joints x 2) and dlc_conf
    # is an array (num_frames x num_joints). Zeros are stored where dlc was uncertain (no result for that joint on
    # that frame)

    # reshape arrays so that they are a long list of individual points
    num_frames = np.shape(pts_wrt_orig_img[0])[0]
    num_joints = np.shape(pts_wrt_orig_img[0])[1]
    total_pts = num_frames * num_joints

    # all_pts = [np.reshape(img_pts, (total_pts, 2)) for img_pts in pts_wrt_orig_img]
    # all_conf = [np.reshape(cam_conf, (total_pts, 1)) for cam_conf in dlc_conf]
    # all_conf = np.hstack(all_conf)
    #
    # # only consider points where confidence > threshold for both cameras
    # valid_pts_bool = (all_conf > min_conf).all(axis=1)
    #
    # valid_pts = [cam_pts[valid_pts_bool] for cam_pts in all_pts]

    return pts_wrt_orig_img, dlc_conf


def refine_calibrations_from_orig_vids(vid_folder_list, parent_directories):
    # this doesn't seem to be working so well. Perhaps better to refine from matched points identified by DLC
    cal_data_parent = parent_directories['cal_data_parent']

    for vf in vid_folder_list:

        mouseID, session_date_str = navigation_utilities.parse_session_dir_name(vf)
        session_date = navigation_utilities.fname_string_to_date(session_date_str)
        calibration_file = navigation_utilities.find_optitrack_calibration_data_name(cal_data_parent, session_date)

        if calibration_file is None or not os.path.exists(calibration_file):
            # if there is no calibration file for this session, skip
            continue
        cal_data = skilled_reaching_io.read_pickle(calibration_file)

        session_nums = navigation_utilities.sessions_in_optitrack_folder(vf)
        # find a pair of videos from each session
        for sn in session_nums:
            vid_pair = navigation_utilities.find_vid_pair_from_session(vf, sn)
            matched_frames = load_vidpair_frames(vid_pair)
            match_points(matched_frames, cal_data)
            pass

        pass
    pass


def match_points(frame_pair, cal_data):
    '''

    :param frame_pair: note that frame_pair should be such that the first image in the list is from camera 1, the second
        image in the list is from camera 2
    :param cal_data:
    :return:
    '''

    if cal_data['calvid_metadata'][0]['cam_num'] == 1:
        # the first elements of lists in the cal_data dictionary is for camera 1
        cam_list = [0, 1]
    else:
        # the first elements of lists in the cal_data dictionary is for camera 2
        cam_list = [1, 0]
    mtx = []
    dist = []
    for i_cam in cam_list:
        mtx.append(cal_data['mtx'][i_cam])
        dist.append(cal_data['dist'][i_cam])

    # first, undistort the images, find the keypoints
    im_ud = []
    sift = cv2.SIFT_create()
    kp = []
    des = []
    for i_cam, mf in enumerate(frame_pair):
        im_ud.append(cv2.undistort(mf, mtx[i_cam], dist[i_cam]))
        a, b = sift.detectAndCompute(im_ud[i_cam], None)
        kp.append(a)
        des.append(b)

    # FLANN parameters
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)  # or pass empty dictionary

    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des[0], des[1], k=2)

    # Need to draw only good matches, so create a mask
    matchesMask = [[0, 0] for i in range(len(matches))]
    # ratio test as per Lowe's paper
    for i, (m, n) in enumerate(matches):
        if m.distance < 0.7 * n.distance:
            matchesMask[i] = [1, 0]
    draw_params = dict(matchColor=(0, 255, 0),
                       singlePointColor=(255, 0, 0),
                       matchesMask=matchesMask,
                       flags=cv2.DrawMatchesFlags_DEFAULT)
    # bf = cv2.BFMatcher()
    # matches = bf.knnMatch(des[0], des[1], k=2)

    # good = []
    # for m,n in matches:
    #     if m.distance < 0.75 * n.distance:
    #         good.append([m])

    # for BF matching
    # img3 = cv2.drawMatchesKnn(im_ud[0], kp[0], im_ud[1], kp[1], good, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    # for FLANN matching
    img3 = cv2.drawMatchesKnn(im_ud[0], kp[0], im_ud[1], kp[1], matches, None, **draw_params)

    plt.figure()
    plt.imshow(img3)
    plt.show()


    pass


def load_vidpair_frames(vid_pair):

    # assume camera 1 should be rotated 180 degrees
    img = []
    for vid in vid_pair:
        video_object = cv2.VideoCapture(vid)
        ret, cur_img = video_object.read()

        if ret:
            vid_metadata = navigation_utilities.parse_Burgess_vid_name(vid)
            if vid_metadata['cam_num'] == 1:
                cur_img = cv2.rotate(cur_img, cv2.ROTATE_180)

            img.append(cv2.cvtColor(cur_img, cv2.COLOR_BGR2GRAY))

    return img

def import_fiji_csv(fname):
    """
    read csv file with points marked in fiji
    :param fname:
    :return:
    """
    # for checkerboards marked manually in fiji PRIOR TO undistorting

    # if file is empty, return empty matrix
    if os.path.getsize(fname) == 0:
        return np.empty(0)

    # determine how many lines are in the .csv file
    with open(fname, newline='\n') as csv_file:
        num_lines = sum(1 for row in csv_file)

    with open(fname, newline='\n') as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        cb_points = np.empty((num_lines-1, 2))
        for i_row, row in enumerate(csv_reader):
            if i_row == 0:
                # check to make sure the header was read in properly
                print(f'Column names are {", ".join(row)}')
            else:
                # read in the rows of checkerboard points
                cb_points[i_row-1, :] = row[-2:]

    return cb_points


def read_cube_calibration_points(calibration_folder, pts_per_board=12):
    """

    :param calibration_folder:
    :return:
    """

    calibration_files = glob.glob(os.path.join(calibration_folder, 'GridCalibration_*.csv'))
    # for each file, there should be 72 total points; 12 per checkerboard
    num_files = len(calibration_files)
    direct_points = np.empty(pts_per_board, 2, 2, num_files)  # num_pts x 2 dims (x,y) x 2 boards (left,right) x num_files
    mirror_points = np.empty(pts_per_board, 2, 2, num_files)  # num_pts x 2 dims (x,y) x 2 boards (left,right) x num_files
    for calib_file in calibration_files:
        cb_pts = import_fiji_csv(calib_file)

        # still working on this, but probably will never actually need it


def sort_points_to_boards(cb_pts):
    """

    :param cb_pts: n x 2 numpy array containing (distorted) checkerboard points from the calibration cubes
    :return:
    """
    #todo: can probably eliminate this - relic from when we were calibrating with cubes instead of videos of checkerboards in a single plane


def fundamental_matrix_from_mirrors(x1, x2):
    """
    function to compute the fundamental matrix for direct camera and mirror image views, taking advantage of the fact
    that F is skew-symmetric in this case. Note x1 and x2 should be undistorted by this point

    :param x1: n x 2 numpy array containing matched points in order from view 1
    :param x2: n x 2 numpy array containing matched points in order from view 2
    :return:
    """
    n1, numcols = x1.shape()
    if numcols != 2:
        print('x1 must have 2 columns')
        return
        #todo: error handling here
    n2, numcols = x2.shape()
    if numcols != 2:
        print('x2 must have 2 columns')
        return
    if n1 != n2:
        print('x1 and x2 must have same number of rows')
        return

    A = np.zeros((n1, 3))
    A[:, 0] = np.multiply(x2[:, 0], x1[:, 1]) - np.multiply(x1[:, 0], x2[:, 1])
    A[:, 1] = x2[:, 0] - x1[:, 0]
    A[:, 2] = x2[:,1] - x1[:, 1]

    # solve the linear system of equations A * [f12,f13,f23]' = 0
    # need to figure out if the matrix needs to be changed using opencv conventions instead of matlab
    _, _, vA = np.linalg.svd(A)
    F = np.zeros((3, 3))
    fvec = vA[:, -1]

    F[0, 1] = fvec[0]
    F[0, 2] = fvec[1]
    F[1, 2] = fvec[2]
    F[1, 0] = -F[0, 1]
    F[2, 0] = -F[0, 2]
    F[2, 1] = -F[1, 2]

    return F


def select_correct_essential_matrix():

    pass


def calibrate_camera_from_video(camera_calibration_vid_name, calibration_parent, cb_size=(6, 9)):
    CALIBRATION_FLAGS = cv2.CALIB_FIX_PRINCIPAL_POINT + cv2.CALIB_ZERO_TANGENT_DIST + cv2.CALIB_FIX_ASPECT_RATIO

    video_object = cv2.VideoCapture(camera_calibration_vid_name)

    im_size = (int(video_object.get(cv2.CAP_PROP_FRAME_WIDTH)),
               int(video_object.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    # Prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    cbrow = cb_size[0]
    cbcol = cb_size[1]
    objp = np.zeros((cbrow * cbcol, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cbcol, 0:cbrow].T.reshape(-1, 2)

    objpoints = []
    imgpoints = []
    frame_counter = 0
    while True:
        video_object.set(cv2.CAP_PROP_POS_FRAMES, frame_counter)
        ret, cur_img = video_object.read()

        if ret:
            frame_counter += 1

            cur_img_gray = cv2.cvtColor(cur_img, cv2.COLOR_BGR2GRAY)
            found_valid_chessboard, corners = cv2.findChessboardCorners(cur_img_gray, cb_size)

            if found_valid_chessboard:
                # refine the points, then save the checkerboard image and a metadata file to disk
                corners2 = cv2.cornerSubPix(cur_img_gray, corners, (11, 11), (-1, -1), criteria)
                imgpoints.append(corners2)
                objpoints.append(objp)
            # else:
            # this is for showing the corners that weren't properly identified if the plotting lines below are commented in
            #     corners2 = corners

            # below is for checking if corners were correctly identified
            # corners_img = cv2.drawChessboardCorners(cur_img, cb_size, corners2, found_valid_chessboard)
            # # cv2.imwrite(corners_img_name, corners_img)
            # cv2.imshow('image', corners_img)
            # cv2.waitKey(0)

        else:
            # finished with the last frame
            break

    video_object.release()

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, im_size, None, None)

    stereo_params = {
        'mtx': mtx,
        'dist': dist,
        'rvecs': rvecs,
        'tvecs': tvecs,
        'im_size': im_size
    }

    calibration_metadata = navigation_utilities.parse_camera_calibration_video_name(camera_calibration_vid_name)

    calibration_name = navigation_utilities.create_calibration_filename(calibration_metadata)
    calibration_folder = create_calibration_file_folder_name(calibration_metadata, calibration_parent)
    if not os.path.exists(calibration_folder):
        os.makedirs(calibration_folder)
    full_calibration_name = os.path.join(calibration_folder, calibration_name)

    skilled_reaching_io.write_pickle(full_calibration_name, stereo_params)


def multi_view_calibration(calibration_vids, cal_data_parent, cb_size=(10, 7)):

    cam_cal_flags = cv2.CALIB_FIX_PRINCIPAL_POINT + cv2.CALIB_ZERO_TANGENT_DIST
    stereo_cal_flags = cv2.CALIB_FIX_INTRINSIC

    vid_name_parts = navigation_utilities.parse_Burgess_calibration_vid_name(calibration_vids[0])
    cal_data_name = navigation_utilities.create_multiview_calibration_data_name(cal_data_parent,
                                                                                vid_name_parts['session_datetime'])

    if not os.path.exists(cal_data_name):
        calibration_data = collect_cb_corners(calibration_vids, cb_size=cb_size)
        # save the imgpoints and objpoints along with metadata
        skilled_reaching_io.write_pickle(cal_data_name, calibration_data)
    else:
        calibration_data = skilled_reaching_io.read_pickle(cal_data_name)


    # if calibration already performed for individual cameras (at least one), skip initializing variables
    # or better yet, let's calibrate the two cameras once well, then just to the stereo calibration on subsequent days

    if 'mtx' not in calibration_data.keys():
        # first, calibrate each camera individually
        # initialize arrays to hold camera intrinsics, distortion coefficients, rotation, translation vectors
        mtx = [[] for ii in calibration_data['cam_objpoints']]
        dist = [[] for ii in calibration_data['cam_objpoints']]
        rvecs = [[] for ii in calibration_data['cam_objpoints']]
        tvecs = [[] for ii in calibration_data['cam_objpoints']]

        for i_cam, objpoints in enumerate(calibration_data['cam_objpoints']):
            # intrinsics haven't been calculated yet for either camera
            imgpoints = calibration_data['cam_imgpoints'][i_cam]
            im_size = calibration_data['im_size'][i_cam]

            print('calibrating camera {:02d}'.format(i_cam + 1))
            ret, mtx[i_cam], dist[i_cam], rvecs[i_cam], tvecs[i_cam] = cv2.calibrateCamera(objpoints[:10], imgpoints[:10], im_size, None, None,
                                                                                           flags=cam_cal_flags)
            calibration_data['mtx'] = mtx
            calibration_data['dist'] = dist
            calibration_data['rvecs'] = rvecs
            calibration_data['tvecs'] = tvecs

            skilled_reaching_io.write_pickle(cal_data_name, calibration_data)
    else:
        for i_cam, objpoints in enumerate(calibration_data['cam_objpoints']):

            # has mtx already been calculated for this camera? it's possible that an empty intrinsics was saved on a previous run
            if len(calibration_data['mtx'][i_cam]) == 0:
                # the intrinsic matrix has not yet been calculated for i_cam
                imgpoints = calibration_data['cam_imgpoints'][i_cam]
                im_size = calibration_data['im_size'][i_cam]

                print('calibrating camera {:02d}'.format(i_cam + 1))
                ret, mtx[i_cam], dist[i_cam], rvecs[i_cam], tvecs[i_cam] = cv2.calibrateCamera(objpoints[:10], imgpoints[:10], im_size, None, None,
                                                                                               flags=cam_cal_flags)
                calibration_data['mtx'] = mtx
                calibration_data['dist'] = dist
                calibration_data['rvecs'] = rvecs
                calibration_data['tvecs'] = tvecs

                skilled_reaching_io.write_pickle(cal_data_name, calibration_data)

    objpoints = calibration_data['stereo_objpoints']
    imgpoints = calibration_data['stereo_imgpoints']

    print('performing stereo calibration')
    retval, cameraMatrix1, distCoeffs1, cameraMatrix2, distCoeffs2, R, T, E, F = cv2.stereoCalibrate(objpoints, imgpoints[0], imgpoints[1],
                                                                                                     calibration_data['mtx'][0], calibration_data['dist'][0],
                                                                                                     calibration_data['mtx'][1], calibration_data['dist'][1],
                                                                                                     im_size,
                                                                                                     flags=stereo_cal_flags)
    pass


def collect_cb_corners(calibration_vids, cb_size):

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    video_object = []
    num_frames = []
    im_size = []
    cal_vid_metadata = []
    for i_vid, cal_vid in enumerate(calibration_vids):
        video_object.append(cv2.VideoCapture(cal_vid))
        num_frames.append(video_object[i_vid].get(cv2.CAP_PROP_FRAME_COUNT))
        im_size.append((int(video_object[i_vid].get(cv2.CAP_PROP_FRAME_WIDTH)), int(video_object[i_vid].get(cv2.CAP_PROP_FRAME_HEIGHT))))
        cal_vid_metadata.append(navigation_utilities.parse_cropped_calibration_video_name(cal_vid))

    num_frames = [int(nf) for nf in num_frames]
    if all(nf == num_frames[0] for nf in num_frames):
        # check that there are the same number of frames in each calibration video

        # Prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
        cbrow = cb_size[0]
        cbcol = cb_size[1]
        objp = np.zeros((cbrow * cbcol, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cbcol, 0:cbrow].T.reshape(-1, 2)

        cam_objpoints = [[] for ii in calibration_vids]
        stereo_objpoints = []
        cam_imgpoints = [[] for ii in calibration_vids]
        stereo_imgpoints = [[] for ii in calibration_vids]

        valid_frames = [[False for frame_num in range(num_frames[0])] for ii in calibration_vids]

        for i_frame in range(num_frames[0]):
            print(i_frame)

            corners2 = [[] for ii in calibration_vids]
            cur_img = [[] for ii in calibration_vids]
            for i_vid, vid_obj in enumerate(video_object):
                vid_obj.set(cv2.CAP_PROP_POS_FRAMES, i_frame)
                ret, cur_img[i_vid] = vid_obj.read()

                if ret:
                    cur_img_gray = cv2.cvtColor(cur_img[i_vid], cv2.COLOR_BGR2GRAY)
                    found_valid_chessboard, corners = cv2.findChessboardCorners(cur_img_gray, cb_size)
                    valid_frames[i_vid][i_frame] = found_valid_chessboard

                    if found_valid_chessboard:
                        corners2[i_vid] = cv2.cornerSubPix(cur_img_gray, corners, (11, 11), (-1, -1), criteria)
                        cam_objpoints[i_vid].append(objp)
                        cam_imgpoints[i_vid].append(corners2[i_vid])

                    # corners_img = cv2.drawChessboardCorners(cur_img[i_vid], cb_size, corners,
                    #                                         found_valid_chessboard)
                    # vid_path, vid_name = os.path.split(calibration_vids[i_vid])
                    # vid_name, _ = os.path.splitext(vid_name)
                    # frame_path = os.path.join(vid_path, vid_name)
                    # if not os.path.isdir(frame_path):
                    #     os.makedirs(frame_path)
                    # frame_name = vid_name + '_frame{:03d}'.format(i_frame) + '.png'
                    # full_frame_name = os.path.join(frame_path, frame_name)
                    # cv2.imwrite(full_frame_name, corners_img)

            # collect all checkerboard points visible in pairs of images
            if valid_frames[0][i_frame] and valid_frames[1][i_frame]:
                # checkerboards were identified in matching frames
                stereo_objpoints.append(objp)
                for i_vid, corner_pts in enumerate(corners2):
                    stereo_imgpoints[i_vid].append(corner_pts)

            # todo: test that the checkerboard points in each imgpoint array are correct
            # below is for checking if corners were correctly identified
            # for i_vid in range(3):
            #     if valid_frames[i_vid][i_frame]:
            #         corners_img = cv2.drawChessboardCorners(cur_img[i_vid], cb_size, corners2[i_vid], found_valid_chessboard)
                    # cv2.imwrite(corners_img_name, corners_img)
                    # plt.imshow(corners_img)
                    # plt.show()

        calibration_data = {
            'cam_objpoints': cam_objpoints,
            'cam_imgpoints': cam_imgpoints,
            'stereo_objpoints': stereo_objpoints,
            'stereo_imgpoints': stereo_imgpoints,
            'valid_frames': valid_frames,
            'im_size': im_size,
            'cb_size': cb_size,
            'cropped_vid_metadata': cal_vid_metadata
        }

        for vid_obj in video_object:
            vid_obj.release()

        return calibration_data

    else:
        # calibration videos have different numbers of frames, so not clear how to line them up

        return none


def verify_checkerboard_points(calibration_vids, calibration_data):

    for i_vid, cal_vid in enumerate(calibration_vids):

        vid_obj = cv2.VideoCapture(cal_vid)
        num_frames = int(vid_obj.get(cv2.CAP_PROP_FRAME_COUNT))
        valid_frame_counter = 0
        for i_frame in range(num_frames):

            if calibration_data['valid_frames'][i_vid][i_frame]:

                vid_obj.set(cv2.CAP_PROP_POS_FRAMES, i_frame)
                ret, cur_img = vid_obj.read()

                corners = calibration_data['cam_imgpoints'][i_vid][valid_frame_counter]
                valid_frame_counter += 1

                corners_img = cv2.drawChessboardCorners(cur_img, calibration_data['cb_size'], corners, calibration_data['valid_frames'][i_vid][i_frame])
                cv2.imshow('image', corners_img)
                cv2.waitKey(0)

        vid_obj.release()


def crop_params_dict_from_sessionrow(session_row, view_list=['dir', 'lm', 'rm']):
    crop_params_dict = dict.fromkeys(view_list, None)
    for view in view_list:
        left_edge = session_row[view + '_left'].values[0]
        right_edge = session_row[view + '_right'].values[0]
        top_edge = session_row[view + '_top'].values[0]
        bot_edge = session_row[view + '_bottom'].values[0]

        if any([pd.isna(left_edge), pd.isna(right_edge), pd.isna(top_edge), pd.isna(bot_edge)]):
            crop_params_dict = {}
            break
        else:
            crop_params_dict[view] = [left_edge,
                                      right_edge,
                                      top_edge,
                                      bot_edge]

    return crop_params_dict


def crop_params_dict_from_ratcal_metadata(cal_vid_path, ratcal_metadata, view_list=['direct', 'leftmirror', 'rightmirror']):

    # find the calibration video name in the table of sessions
    ratIDs = list(ratcal_metadata.keys())
    _, cal_vid_name = os.path.split(cal_vid_path)

    crop_params_dict = None

    for ratID in ratIDs:
        # loop through each rat database. If the calibration video is used for this rat, use the same cropping coordinates
        # as we will use for the rat videos for this session
        current_df = ratcal_metadata[ratID]

        session_row = current_df[(current_df['cal_vid_name_mirrors'] == cal_vid_name)]

        if session_row.shape[0] == 1:
            crop_params_dict = dict.fromkeys(view_list, None)
            for view in view_list:
                left_edge = session_row[view + '_left'].values[0]
                right_edge = session_row[view + '_right'].values[0]
                top_edge = session_row[view + '_top'].values[0]
                bot_edge = session_row[view + '_bottom'].values[0]

                if any([pd.isna(left_edge), pd.isna(right_edge), pd.isna(top_edge), pd.isna(bot_edge)]):
                    crop_params_dict = {}
                    break
                else:
                    crop_params_dict[view] = [left_edge,
                                              right_edge,
                                              top_edge,
                                              bot_edge]

    return crop_params_dict


def camera_board_from_df(session_row):

    square_length = float(session_row['square_length_camera'].values[0])
    nrows = session_row['nrows_camera'].values[0]
    ncols = session_row['ncols_camera'].values[0]

    board_type = session_row['board_type_camera'].values[0]

    if 'charuco' in board_type.lower():
        marker_length = float(session_row['marker_length_camera'].values[0])
        marker_bits, dict_size = dict_from_boardtype(board_type)
        cam_board = create_charuco(nrows, ncols, square_length, marker_length, marker_bits=marker_bits, dict_size=dict_size)
    elif board_type.lower() in ['chessboard', 'checkerboard']:
        cam_board = create_checkerboard(nrows, ncols, square_length)

    return cam_board


def dict_from_boardtype(board_type):
    '''

    :param board_type: string of form 'charuco_dict' where 'dict' is of the form (for example) '4X4_dictsize' where dictsize is 50, 250, etc.
    :return:
    '''

    btype_parts = board_type.split('_')

    marker_bits = int(btype_parts[1][0])
    dict_size = int(btype_parts[2])

    return marker_bits, dict_size


def mirror_board_from_df(session_row):

    square_length = float(session_row['square_length_mirrors'].values[0])
    nrows = session_row['nrows_mirrors'].values[0]
    ncols = session_row['ncols_mirrors'].values[0]

    board_type = session_row['board_type_mirrors'].values[0]

    if 'charuco' in board_type.lower():
        marker_length = float(session_row['marker_length_mirrors'].values[0])
        marker_bits, dict_size = dict_from_boardtype(board_type)
        mirror_board = create_charuco(nrows, ncols, square_length, marker_length, marker_bits=marker_bits,
                               dict_size=dict_size)

    elif board_type.lower() in ['chessboard', 'checkerboard']:
        mirror_board = create_checkerboard(nrows, ncols, square_length)

    # test to make sure this board matches the calibration board


    return mirror_board


def mirror_2sidedboards_from_df(session_row):

    square_length = float(session_row['square_length_mirrors'].values[0])
    nrows = session_row['nrows_mirrors'].values[0]
    ncols = session_row['ncols_mirrors'].values[0]

    board_type = session_row['board_type_mirrors'].values[0]
    start_marker_left = session_row['start_marker_left'].values[0]
    start_marker_right = session_row['start_marker_right'].values[0]

    n_aruco_markers = int(np.ceil((ncols * nrows) / 2))
    left_board_marker_ids = np.array(range(start_marker_left, start_marker_left + n_aruco_markers))
    right_board_marker_ids = np.array(range(start_marker_right, start_marker_right + n_aruco_markers))

    marker_length = float(session_row['marker_length_mirrors'].values[0])
    marker_bits, dict_size = dict_from_boardtype(board_type)
    mirror_board_left = create_charuco(nrows, ncols, square_length, marker_length, marker_bits=marker_bits,
                           dict_size=dict_size, ids=left_board_marker_ids)
    mirror_board_right = create_charuco(nrows, ncols, square_length, marker_length, marker_bits=marker_bits,
                           dict_size=dict_size, ids=right_board_marker_ids)

    # test to make sure this board matches the calibration board

    return mirror_board_left, mirror_board_right


def create_charuco(squaresX, squaresY, square_length, marker_length, marker_bits=4, dict_size=50, aruco_dict=None, ids=None, manually_verify=False):

    board = CharucoBoard(int(squaresX), int(squaresY), square_length, marker_length,
                             marker_bits=marker_bits,
                             dict_size=dict_size,
                             aruco_dict=aruco_dict,
                             ids=ids,
                             manually_verify=manually_verify)

    # just to test that the board really looks like the board used for calibration
    # img = board.board.generateImage((600, 600))
    # fig = plt.figure()
    # ax = fig.add_subplot()
    # ax.imshow(img)
    # plt.show()



    return board


def create_checkerboard(squaresX, squaresY, square_length, manually_verify=False):

    board = Checkerboard(squaresX, squaresY, square_length, manually_verify=manually_verify)

    return board


def write_board_image(board, dpi, calib_dir, units='mm'):
    if type(board) is Checkerboard:
        # write_checkerboard_image(board, dpi, calib_dir, units=units)
        pass
    elif type(board) is CharucoBoard:
        write_charuco_image(board, dpi, calib_dir, units=units)


def write_checkerboard_image(board, dpi, calib_dir, units='mm'):
    #todo: will have to build this, but for now just skipping it
    x_total = int(board.squaresX * board.square_length)
    y_total = int(board.squaresY * board.square_length)

    fname = '_'.join(['checkerboard',
                      '{:d}x{:d}'.format(y_total, x_total),
                      '{:d}x{:d}'.format(board.squaresY, board.squaresX),
                      '{:d}'.format(int(board.square_length)),
                      '{:d}dpi.tiff'.format(dpi)])
    fname = os.path.join(calib_dir, fname)

    if units.lower() == 'mm':
        cf = 25.4
    elif units.lower() == 'cm':
        cf = 2.54
    elif units.lower() in ['inch', 'inches']:
        cf = 1.

    xpixels = round(dpi * x_total / cf)
    ypixels = round(dpi * y_total / cf)

    img = board.board.generateImage((xpixels,ypixels))

    cv2.imwrite(fname, img)


def write_charuco_image(board, dpi, calib_dir, units='mm'):

    x_total = int(board.squaresX * board.square_length)
    y_total = int(board.squaresY * board.square_length)

    board_dict = board.board.getDictionary()
    dict_size = board_dict.bytesList.shape[0]
    marker_bits = board_dict.markerSize
    ids = board.get_ids()

    fname = '_'.join(['charuco',
                      '{:d}x{:d}'.format(y_total, x_total),
                      '{:d}x{:d}'.format(board.squaresY, board.squaresX),
                      '{:d}'.format(int(board.square_length)),
                      '{:d}'.format(int(board.marker_length)),
                      'startid{:d}'.format(ids[0]),
                      'DICT',
                      '{:d}x{:d}'.format(marker_bits, marker_bits),
                      '{:d}'.format(dict_size),
                      '{:d}dpi.tiff'.format(dpi)])
    fname = os.path.join(calib_dir, fname)

    if units.lower() == 'mm':
        cf = 25.4
    elif units.lower() == 'cm':
        cf = 2.54
    elif units.lower() in ['inch', 'inches']:
        cf = 1.

    xpixels = round(dpi * x_total / cf)
    ypixels = round(dpi * y_total / cf)

    img = board.board.generateImage((xpixels,ypixels))

    cv2.imwrite(fname, img)


def crop_calibration_video(calib_vid,
                           session_row,
                           calib_crop_top=100,
                           filtertype='',
                           view_list=['dir', 'lm', 'rm']):

    cc_metadata = navigation_utilities.parse_camera_calibration_video_name(calib_vid)

    session_date = cc_metadata['time'].date()

    crop_params_dict = crop_params_dict_from_sessionrow(session_row, view_list=view_list)

    if crop_params_dict is None:
        return None

    cropped_vid_names = []
    if crop_params_dict:
        # make sure there is plenty of height. crop_params_dict should have keys 'direct','leftmirror','rightmirror'
        # top of cropping window is probably too low for the calibration videos if based on the reaching videos

        calibration_crop_params_dict = crop_params_dict

        for key in calibration_crop_params_dict:
            if 'mirror' in key:
                # if this is one of the mirror views, the cropped video should be flipped left to right
                fliplr = False
                # I think we don't want to flip them for now, will flip them left to right after undistortion
            else:
                fliplr = False
            # calibration_crop_params_dict[key][2] = calib_crop_top

            full_cropped_vid_name = navigation_utilities.create_cropped_calib_vid_name(calib_vid, key, calibration_crop_params_dict, fliplr)
            cropped_vid_names.append(full_cropped_vid_name)
            if os.path.isfile(full_cropped_vid_name):
                # skip if already cropped
                continue

            crop_videos.crop_video(calib_vid,
                                   full_cropped_vid_name,
                                   calibration_crop_params_dict[key],
                                   key,
                                   filtertype=filtertype,
                                   fliplr=fliplr)

    return cropped_vid_names


def multi_mirror_calibration(calibration_data, calibration_summary_name):
    '''
    calibrate across multiple views
    :param calibration_data:
    :return:
    '''

    # initialize camera matrices for direct-->leftmirror, direct-->rightmirror, and leftmirror-->rightmirror
    # todo: initialize camera/fundamental/essential matrices for each set of views and prove that we can reconstruct the
    # chessboard images
    keys = calibration_data.keys()
    if 'camera_intrinsics' not in keys:
        calibration_data = camera_calibration_from_mirror_vids(calibration_data, calibration_summary_name)
    pass


def calibrate_all_Burgess_vids(parent_directories, cb_size=(7, 10), checkerboard_square_size=7.):
    '''
    perform calibration for all checkerboard videos stored in appropriate directory structure under cal_vid_parent.
    Write results into directory structure under cal_vid_data
    :param cal_vid_parent: parent directory for calibration videos. Directory structure should be:
        cal_vid_parent-->
    :param cal_data_parent: parent directory for calibration data extracted from calibration videos. Directory structure should be:
        cal_data_parent
    :param cb_size:
    :param checkerboard_square_size:
    :return:
    '''

    cal_vids_parent = parent_directories['cal_vids_parent']
    cal_data_parent = parent_directories['cal_data_parent']

    paired_cal_vids = navigation_utilities.find_Burgess_calibration_vids(cal_vids_parent)
    '''
    note that find_Burgess_calibration_vids relies on glob, which may not return file names in alphabetical order. This 
    is important because the calibration videos for different cameras may show up in different orders (i.e., calibration
    video for camera 2 may appear in the list before camera 1. This needs to be fixed so that the camera matrices,
    including extrinsics for multi-views are in the right order. That is, R and T should always be rotation and
    translation of camera 2 with respect to camera 1, not the other way around in some instances
    '''
    for vid_pair in paired_cal_vids:

        sorted_vid_pair = navigation_utilities.sort_optitrack_calibration_vid_names_by_camera_number(vid_pair)
        calvid_metadata = [navigation_utilities.parse_Burgess_calibration_vid_name(vid) for vid in sorted_vid_pair]
        # sort vid_pair so that file names are in order of camera number

        cal_data_name = navigation_utilities.create_optitrack_calibration_data_name(cal_data_parent,
                                                                                    calvid_metadata[0]['session_datetime'])
        # comment back in when done testing
        if not os.path.isfile(cal_data_name):
            # collect the checkerboard points, write to file
            collect_cbpoints_Burgess(sorted_vid_pair, cal_data_parent, cb_size=cb_size, checkerboard_square_size=checkerboard_square_size)

        calibrate_Burgess_session(cal_data_name, sorted_vid_pair, parent_directories)


def collect_cbpoints_Burgess(vid_pair, cal_data_parent, cb_size=(7, 10), checkerboard_square_size=7.):
    '''

    :param vid_pair:
    :param cal_data_parent: parent directory for folders containing pickle files with calibration results. Has structure:
        cal_data_parent-->calibration_data_YYYY-->calibration_data_YYYYmm
    :param cb_size:
    :param checkerboard_square_size:
    :return:
    '''

    # extract metadata from file names. Note that cam 01 is upside down

    calvid_metadata = [navigation_utilities.parse_Burgess_calibration_vid_name(vid) for vid in vid_pair]
    cal_data_name = navigation_utilities.create_optitrack_calibration_data_name(cal_data_parent,
                                                                                calvid_metadata[0]['session_datetime'])
    # if os.path.isfile(cal_data_name):
    #     # if file already exists, assume cb points have already been collected
    #     return

        # camera calibrations have been performed, now need to do stereo calibration

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    cb_search_window = (5, 5)
    # CBOARD_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FILTER_QUADS

    # create video objects for each calibration_video
    vid_obj = []
    num_frames = []
    im_size = []
    vid_root_names = []
    for i_vid, vid_name in enumerate(vid_pair):
        _, cur_root_name = os.path.split(vid_name)
        vid_root_names.append(cur_root_name)
        vid_obj.append(cv2.VideoCapture(vid_name))
        num_frames.append(int(vid_obj[i_vid].get(cv2.CAP_PROP_FRAME_COUNT)))
        im_size.append((int(vid_obj[i_vid].get(cv2.CAP_PROP_FRAME_WIDTH)), int(vid_obj[i_vid].get(cv2.CAP_PROP_FRAME_HEIGHT))))

    if all(nf == num_frames[0] for nf in num_frames):
        # check that there are the same number of frames in each calibration video

        # Prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
        cbrow = cb_size[0]
        cbcol = cb_size[1]
        objp = np.zeros((cbrow * cbcol, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cbrow, 0:cbcol].T.reshape(-1, 2)

        cam_objpoints = [[] for ii in vid_pair]
        stereo_objpoints = []
        cam_imgpoints = [[] for ii in vid_pair]
        stereo_imgpoints = [[] for ii in vid_pair]

    # create boolean lists to track which frames have valid checkerboard images. Writing so that can expand to more
    # views eventually
    # valid_frames is a list of length num_cameras of lists that each are of length num_frames
    valid_frames = [[False for frame_num in range(num_frames[0])] for ii in vid_pair]
    stereo_frames = []
    for i_frame in range(num_frames[0]):
        print('frame number: {:04d} for {} and {}'.format(i_frame, vid_root_names[0], vid_root_names[1]))

        corners2 = [[] for ii in vid_pair]
        cur_img = [[] for ii in vid_pair]
        for i_vid, vo in enumerate(vid_obj):
            vo.set(cv2.CAP_PROP_POS_FRAMES, i_frame)
            ret, cur_img[i_vid] = vo.read()

            # test_img_name = os.path.join(cal_data_parent, 'test_cam{:02d}.jpg'.format(calibration_metadata[i_vid]['cam_num']))
            # cv2.imwrite(test_img_name, cur_img[i_vid])

            if ret:
                if calvid_metadata[i_vid]['cam_num'] == 1:
                    # rotate the image 180 degrees
                    cur_img[i_vid] = cv2.rotate(cur_img[i_vid], cv2.ROTATE_180)

                cur_img_gray = cv2.cvtColor(cur_img[i_vid], cv2.COLOR_BGR2GRAY)
                # NOTE, tried using several flag options for finChessboardCorners, but didn't help with detection
                found_valid_chessboard, corners = cv2.findChessboardCorners(cur_img_gray, cb_size)
                valid_frames[i_vid][i_frame] = found_valid_chessboard

                if found_valid_chessboard:
                    corners2[i_vid] = cv2.cornerSubPix(cur_img_gray, corners, cb_search_window, (-1, -1), criteria)
                    cam_objpoints[i_vid].append(objp)
                    cam_imgpoints[i_vid].append(corners2[i_vid])

                    corners_img = cv2.drawChessboardCorners(cur_img[i_vid], cb_size, corners2[i_vid],
                                                            found_valid_chessboard)

                else:
                    corners_img = cv2.drawChessboardCorners(cur_img[i_vid], cb_size, corners,
                                                            found_valid_chessboard)
                # vid_path, vid_name = os.path.split(calibration_vids[i_vid])
                # vid_name, _ = os.path.splitext(vid_name)
                # frame_path = os.path.join(vid_path, vid_name)
                # if not os.path.isdir(frame_path):
                #     os.makedirs(frame_path)

                session_date_string = navigation_utilities.datetime_to_string_for_fname(calvid_metadata[i_vid]['session_datetime'])
                test_save_dir = os.path.join(cal_data_parent, 'corner_images', session_date_string, 'cam{:02d}'.format(calvid_metadata[i_vid]['cam_num']))
                if not os.path.isdir(test_save_dir):
                    os.makedirs(test_save_dir)

                test_img_name = os.path.join(test_save_dir,
                                             'test_cboard_{}_cam{:02d}_frame{:04d}.jpg'.format(session_date_string, calvid_metadata[i_vid]['cam_num'], i_frame))
                # frame_name = vid_name + '_frame{:03d}'.format(i_frame) + '.png'

                cv2.imwrite(test_img_name, corners_img)

        # collect all checkerboard points visible in pairs of images
        if valid_frames[0][i_frame] and valid_frames[1][i_frame]:
            # checkerboards were identified in matching frames
            stereo_objpoints.append(objp)
            stereo_frames.append(i_frame)

            for i_vid, corner_pts in enumerate(corners2):
                stereo_imgpoints[i_vid].append(corner_pts)

        # todo: test that the checkerboard points in each imgpoint array are correct
        # below is for checking if corners were correctly identified
        # for i_vid in range(3):
        #     if valid_frames[i_vid][i_frame]:
        #         corners_img = cv2.drawChessboardCorners(cur_img[i_vid], cb_size, corners2[i_vid], found_valid_chessboard)
        # cv2.imwrite(corners_img_name, corners_img)
        # plt.imshow(corners_img)
        # plt.show()

    calibration_data = {
        'cam_objpoints': cam_objpoints,
        'cam_imgpoints': cam_imgpoints,
        'stereo_objpoints': stereo_objpoints,
        'stereo_imgpoints': stereo_imgpoints,
        'stereo_frames': stereo_frames,         # frame numbers for which valid checkerboards were found for both cameras
        'valid_frames': valid_frames,
        'im_size': im_size,
        'cb_size': cb_size,
        'checkerboard_square_size': checkerboard_square_size,
        'calvid_metadata': calvid_metadata
    }

    skilled_reaching_io.write_pickle(cal_data_name, calibration_data)

    for vo in vid_obj:
        vo.release()


def compare_calibration_files(calib_folder):

    calib_files = glob.glob(os.path.join(calib_folder, '*.pickle'))
    all_cal_data = []
    for calib_file in calib_files:
        all_cal_data.append(skilled_reaching_io.read_pickle(calib_file))


def show_cal_images_with_epilines(cal_metadata, parent_directories, plot_undistorted=False):

    # find the videos containing the original calibration videos
    cal_vids_parent = parent_directories['cal_vids_parent']
    cal_videos = navigation_utilities.find_calibration_videos_optitrack(cal_metadata, cal_vids_parent)

    cal_vid_folder, _ = os.path.split(cal_videos[0])

    # find the directory containing the calibration data files
    cal_data_parent = parent_directories['cal_data_parent']
    cal_data_file = navigation_utilities.find_optitrack_calibration_data_name(cal_data_parent, cal_metadata['datetime'])

    # read in calibration data
    cal_data = skilled_reaching_io.read_pickle(cal_data_file)

    w = cal_data['im_size'][0][0]
    h = cal_data['im_size'][0][1]

    # loop through stereo pairs
    vid_objects = [cv2.VideoCapture(cal_vid) for cal_vid in cal_videos]
    cal_vid_metadata = [navigation_utilities.parse_Burgess_calibration_vid_name(cal_vid) for cal_vid in cal_videos]
    cam_num = [cal_vid_md['cam_num'] for cal_vid_md in cal_vid_metadata]
    stereo_imgpoints = cal_data['stereo_imgpoints']

    # E_from_norm, msk_norm = skilled_reaching_calibration.recalculate_E_from_stereo_matches(cal_data)

    for i_frame, frame_num in enumerate(cal_data['frames_for_stereo_calibration']):

        fig, axs = create_cal_frame_figure(w, h, ax3d=[(1, 0)], scale=1.0, dpi=200, nrows=2, ncols=2, wspace=0.05, hspace=0.01, lmargin=0.01, rmargin=0.95, botmargin=0.01, topmargin=0.95)
        img = []
        cb_pts = []
        for cal_idx in range(2):
            vid_objects[cal_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            _, new_img = vid_objects[cal_idx].read()
            ax_idx = cam_num[cal_idx] - 1

            mtx = cal_data['mtx'][ax_idx]
            dist = cal_data['dist'][ax_idx]

            other_mtx = cal_data['mtx'][1-ax_idx]
            other_dist = cal_data['dist'][1 - ax_idx]

            if cam_num[cal_idx] == 1:
                new_img = cv2.rotate(new_img, cv2.ROTATE_180)

            current_cbpoints = stereo_imgpoints[ax_idx][i_frame]
            other_cbpoints = stereo_imgpoints[1-ax_idx][i_frame]

            current_cbpoints_udnorm = cv2.undistortPoints(current_cbpoints, mtx, dist)
            other_cbpoints_udnorm = cv2.undistortPoints(other_cbpoints, other_mtx, other_dist)

            current_cbpoints_ud = cvb.unnormalize_points(current_cbpoints_udnorm, mtx)
            current_cbpoints_ud = current_cbpoints_ud.reshape((-1, 1, 2)).astype('float32')
            other_cbpoints_ud = cvb.unnormalize_points(other_cbpoints_udnorm, other_mtx)
            other_cbpoints_ud = other_cbpoints_ud.reshape((-1, 1, 2)).astype('float32')

            cb_pts = [np.zeros(np.shape(current_cbpoints)), np.zeros(np.shape(current_cbpoints))]
            if plot_undistorted:
                cb_pts[ax_idx] = current_cbpoints_ud
                cb_pts[1-ax_idx] = other_cbpoints_ud
            else:
                cb_pts[ax_idx] = current_cbpoints
                cb_pts[1-ax_idx] = other_cbpoints

            # cam_num is the camera number for each calibration video. ax_idx is also the index for mtx and dist in the cal_data dictionary for this camera (I think)

            new_img_ud = cv2.undistort(new_img, mtx, dist)

            if plot_undistorted:
                cb_img = cv2.drawChessboardCorners(new_img_ud, cal_data['cb_size'], current_cbpoints_ud, True)
                other_cbpoints_for_plot = other_cbpoints_ud
            else:
                cb_img = cv2.drawChessboardCorners(new_img, cal_data['cb_size'], current_cbpoints, True)
                other_cbpoints_for_plot = other_cbpoints
            img.append(cb_img)
            ax_idx = cam_num[cal_idx] - 1

            plot_utilities.draw_epipolar_lines(cb_img, cal_data, cam_num[cal_idx], other_cbpoints, [], use_ffm=False, markertype=['o', '+'], ax=axs[0][ax_idx])
            F_array = np.stack((cal_data['F'], cal_data['F_ffm'], cal_data['F_ffm']), axis=0)
            plot_utilities.compare_epipolar_lines(cb_img, cal_data, cam_num[cal_idx], other_cbpoints, [], F_array,
                                               markertype=['o', '+'], ax=axs[0][ax_idx])

        world_points, reprojected_pts = cvb.triangulate_points(cb_pts, cal_data)
        for ax_idx in range(2):
            axs[0][ax_idx].scatter(reprojected_pts[ax_idx][:, 0], reprojected_pts[ax_idx][:, 1], edgecolors='k', s=6, marker='s', facecolor='none')

        pt_colors = [[0., 0., 1.],
                       [0., 128. / 255., 1.],
                       [0., 200. / 255., 200. / 255.],
                       [0., 1., 0],
                       [200. / 255., 200. / 255., 0.],
                       [1., 0., 0.],
                       [1., 0., 1.]]
        num_pts = np.shape(world_points)[0]
        for i_pt in range(num_pts):
            col_idx = int(i_pt / 7.) % 7
            axs[1][0].scatter(world_points[i_pt, 0], world_points[i_pt, 1], world_points[i_pt, 2], c=pt_colors[col_idx])
        axs[1][0].view_init(elev=110., azim=90.)

        datestring = navigation_utilities.datetime_to_string_for_fname(cal_metadata['datetime'])
        if plot_undistorted:
            jpg_name = '_'.join(('stereotest',
                                 datestring,
                                 'frame{:04d}'.format(frame_num),
                                 'undistorted.jpg'))
        else:
            jpg_name = '_'.join(('stereotest',
                                 datestring,
                                 'frame{:04d}.jpg'.format(frame_num)))
        jpg_name = os.path.join(cal_vid_folder, jpg_name)

        plt.show()
        plt.savefig(jpg_name)
        plt.close(fig)


def create_cal_frame_figure(width, height, ax3d=None, scale=1.0, dpi=100, nrows=1, ncols=1, wspace=0.05, hspace=0.05, lmargin=0.01, rmargin=0.95, botmargin=0.01, topmargin=0.95):

    # create a figure with adjacent axes

    fig_width = (width * scale / dpi) * ncols
    fig_height = (height * scale / dpi) * nrows
    fig = plt.figure(
        frameon=False, figsize=(fig_width, fig_height), dpi=dpi
    )
    fig.tight_layout()

    available_panel_w = rmargin - lmargin - ((ncols - 1) * wspace)
    available_panel_h = topmargin - botmargin - ((nrows - 1) * hspace)
    panel_width = available_panel_w / ncols
    panel_height = available_panel_h / nrows
    axs = []
    for i_row in range(nrows):
        ax_row = []
        bottom = topmargin - i_row * (panel_height + hspace) - panel_height
        # top = topmargin - i_row * (panel_width + hspace)
        for i_col in range(ncols):
            idx = (i_row * ncols) + i_col + 1

            # TEST IF THIS AXES SHOULD BE 3D
            if (i_row, i_col) in ax3d:
                ax_row.append(fig.add_subplot(nrows, ncols, idx, projection='3d'))
                ax_row[i_col].set_xlabel('x')
                ax_row[i_col].set_ylabel('y')
                ax_row[i_col].set_zlabel('z')
                ax_row[i_col].invert_zaxis()
            else:
                ax_row.append(fig.add_subplot(nrows, ncols, idx))
                ax_row[i_col].axis("off")
                ax_row[i_col].set_xlim(0, width)
                ax_row[i_col].set_ylim(0, height)
            ax_row[i_col].invert_yaxis()

            left = lmargin + i_col * (panel_width + wspace)
            # right = lmargin + i_col * (panel_width + wspace) + panel_width

            ax_row[i_col].set_position([left, bottom, panel_width, panel_height])

        axs.append(ax_row)

    return fig, axs


def calibrate_single_camera(cal_vid, board, num_frames2use=20, min_pts_per_frame=10):
    '''

    :param cal_vid:
    :param board:
    :param num_frames2use:
    :param min_pts_per_frame: minimum number of identified charuco points needed in each frame for calibration.
        8 or more should be adequate, but I think if they're colinear the algorithm collapses. Made default 10 and that
        seemed to fix the error (DL, 11/14/2024)
    :return:
    '''
    CALIBRATION_FLAGS = cv2.CALIB_FIX_PRINCIPAL_POINT + cv2.CALIB_ZERO_TANGENT_DIST + cv2.CALIB_FIX_ASPECT_RATIO

    rows, size = detect_video_pts(cal_vid, board, camera=None, skip=1)
    # size is (w, h)
    # rows = board.detect_video(cal_vid, prefix=None, skip=skip, progress=True)

    objp, imgp = board.get_all_calibration_points(rows)

    skip = int(len(objp) / num_frames2use)

    #
    mixed = [(o, i) for (o, i) in zip(objp, imgp) if len(o) >= min_pts_per_frame]
    valid_frames = [ii for ii, o in enumerate(objp) if len(o) >= min_pts_per_frame]

    objp, imgp = zip(*mixed)

    # matrix = cv2.initCameraMatrix2D(objp, imgp, tuple(size))
    num_frames = len(objp)
    n_charuco_pts_per_frame = np.array([len(row['ids']) for row in rows])
    frames_to_use = list(range(0, num_frames, skip))
    objp_to_use = [objp[ii] for ii in frames_to_use]
    imgp_to_use = [imgp[ii] for ii in frames_to_use]
    try:
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objp_to_use, imgp_to_use, size, None, None, flags=CALIBRATION_FLAGS)
    except:
        pass

    cam_intrinsic_data = {'ret': ret,
                          'mtx': mtx,
                          'dist': dist,
                          'rvecs': rvecs,
                          'tvecs': tvecs,
                          'obj': objp,
                          'valid_frames': valid_frames,
                          'frames_used': frames_to_use}
    # valid_frames are frames in which >= 7 valid points were detected (frame numbers in the actual movie)
    # frames_used are the indices of the valid_frames used for calibration

    return cam_intrinsic_data


def collect_matched_mirror_points(merged, board):

    # this will contain the number of points from each frame and which points were identified (more relevant for charuco than for checkerboard)
    # first dictionary in this list is for the left mirror, second dictionary is for the right mirror
    matched_points_metadata = [{'framenumbers': [],'ptids': []}, {'framenumbers': [],'ptids': []}]
    if type(board) is Checkerboard:
        # find the first element of merged that has a 'dir' view entry
        max_pts_per_frame = 0
        for merged_row in merged:
            if 'dir' in list(merged_row.keys()):
                max_pts_per_frame = max(max_pts_per_frame, np.shape(merged_row['dir']['corners'])[0])

        # count up all merged rows that contain leftmirror points
        leftmirror_rows = [mr for mr in merged if 'lm' in mr.keys() and 'dir' in mr.keys()]
        rightmirror_rows = [mr for mr in merged if 'rm' in mr.keys() and 'dir' in mr.keys()]

        num_leftmirror_rows = len(leftmirror_rows)
        num_leftmirror_pts = num_leftmirror_rows * max_pts_per_frame

        num_rightmirror_rows = len(rightmirror_rows)
        num_rightmirror_pts = num_rightmirror_rows * max_pts_per_frame

        # initialize arrays to hold image points and object points for calibration
        leftmirror_imgp = np.empty((num_leftmirror_pts, 1, 2))
        directleft_imgp = np.empty((num_leftmirror_pts, 1, 2))
        rightmirror_imgp = np.empty((num_rightmirror_pts, 1, 2))
        directright_imgp = np.empty((num_rightmirror_pts, 1, 2))

        left_objp = np.empty((num_leftmirror_pts, 3))
        right_objp = np.empty((num_rightmirror_pts, 3))

        current_lm_row = 0
        current_rm_row = 0
        for merged_row in leftmirror_rows:
            imgp_direct = merged_row['dir']['corners']
            imgp_mirror = merged_row['lm']['corners']

            n_row_pts = np.shape(imgp_direct)[0]

            leftmirror_imgp[current_lm_row:current_lm_row+n_row_pts, :, :] = imgp_mirror
            directleft_imgp[current_lm_row:current_lm_row+n_row_pts, :, :] = imgp_direct

            # calculate object points here for this specific frame
            cbcol = min(board.squaresX, board.squaresY)   # workaround to make sure number of columns is smaller; this is true for our SR experiments but may not be universally true  # merged_row['dir']['n_cols']
            cbrow = max(board.squaresX, board.squaresY)    # merged_row['dir']['n_rows']
            objp = np.zeros((n_row_pts, 3), np.float32)
            objp[:, :2] = np.mgrid[0:cbcol, 0:cbrow].T.reshape(-1, 2)
            objp *= board.get_square_length()
            # objp = board.objPoints

            left_objp[current_lm_row:current_lm_row+n_row_pts, :] = objp

            matched_points_metadata[0]['framenumbers'].append(merged_row['dir']['framenum'])
            matched_points_metadata[0]['ptids'].append(merged_row['dir']['ids'])

            current_lm_row += n_row_pts

        left_objp = left_objp[:current_lm_row, :]
        leftmirror_imgp = leftmirror_imgp[:current_lm_row, :]
        directleft_imgp = directleft_imgp[:current_lm_row, :]

        for merged_row in rightmirror_rows:
            imgp_direct = merged_row['dir']['corners']
            imgp_mirror = merged_row['rm']['corners']

            n_row_pts = np.shape(imgp_direct)[0]

            rightmirror_imgp[current_rm_row:current_rm_row + n_row_pts, :, :] = imgp_mirror
            directright_imgp[current_rm_row:current_rm_row + n_row_pts, :, :] = imgp_direct

            # calculate object points here for this specific frame
            cbcol = min(board.squaresX, board.squaresY)   # workaround to make sure number of columns is smaller; this is true for our SR experiments but may not be universally true  # merged_row['dir']['n_cols']
            cbrow = max(board.squaresX, board.squaresY)    # merged_row['dir']['n_rows']
            objp = np.zeros((n_row_pts, 3), np.float32)
            objp[:, :2] = np.mgrid[0:cbcol, 0:cbrow].T.reshape(-1, 2)
            objp *= board.get_square_length()

            right_objp[current_rm_row:current_rm_row + n_row_pts, :] = objp

            matched_points_metadata[1]['framenumbers'].append(merged_row['dir']['framenum'])
            matched_points_metadata[1]['ptids'].append(merged_row['dir']['ids'])

            current_rm_row += n_row_pts

        right_objp = right_objp[:current_rm_row, :]
        rightmirror_imgp = rightmirror_imgp[:current_rm_row, :]
        directright_imgp = directright_imgp[:current_rm_row, :]

    elif type(board) is CharucoBoard:
        leftmirror_rows = [mr for mr in merged if 'lm' in mr.keys() and 'dir' in mr.keys()]
        rightmirror_rows = [mr for mr in merged if 'rm' in mr.keys() and 'dir' in mr.keys()]

        objp = board.get_object_points()

        num_left_rows_in_imgp = 0
        for merged_row in leftmirror_rows:
            sorted_direct_imgp, sorted_mirror_imgp, sorted_objp, sorted_corner_idx = match_points_in_charuco_row(merged_row, objp, 'lm')

            if sorted_direct_imgp.any():
                # if matched points were found for this row
                if num_left_rows_in_imgp == 0:
                    leftmirror_imgp = sorted_mirror_imgp
                    directleft_imgp = sorted_direct_imgp
                    left_objp = sorted_objp
                else:
                    leftmirror_imgp = np.vstack((leftmirror_imgp, sorted_mirror_imgp))
                    directleft_imgp = np.vstack((directleft_imgp, sorted_direct_imgp))
                    left_objp = np.vstack((left_objp, sorted_objp))

                matched_points_metadata[0]['framenumbers'].append(merged_row['dir']['framenum'])
                matched_points_metadata[0]['ptids'].append(sorted_corner_idx)
                # matched_points_metadata[0]['ptids'].append(merged_row['direct']['ids'])

                num_left_rows_in_imgp += 1

        num_right_rows_in_imgp = 0
        for merged_row in rightmirror_rows:
            sorted_direct_imgp, sorted_mirror_imgp, sorted_objp, sorted_corner_idx = match_points_in_charuco_row(
                merged_row, objp, 'rm')

            if sorted_direct_imgp.any():
                # if matched points were found for this row
                if num_right_rows_in_imgp == 0:
                    rightmirror_imgp = sorted_mirror_imgp
                    directright_imgp = sorted_direct_imgp
                    right_objp = sorted_objp
                else:
                    rightmirror_imgp = np.vstack((rightmirror_imgp, sorted_mirror_imgp))
                    directright_imgp = np.vstack((directright_imgp, sorted_direct_imgp))
                    right_objp = np.vstack((right_objp, sorted_objp))

                matched_points_metadata[1]['framenumbers'].append(merged_row['dir']['framenum'])
                # matched_points_metadata[1]['ptids'].append(merged_row['direct']['ids'])
                matched_points_metadata[1]['ptids'].append(sorted_corner_idx)

                num_right_rows_in_imgp += 1

        if num_left_rows_in_imgp == 0:
            # there weren't any matched points for the left mirror
            leftmirror_imgp = None
            directleft_imgp = None
            left_objp = None

        if num_right_rows_in_imgp == 0:
            # there weren't any matched points for the left mirror
            rightmirror_imgp = None
            directright_imgp = None
            right_objp = None


    stereo_cal_points = {'leftmirror': leftmirror_imgp,
                         'directleft': directleft_imgp,
                         'left_objp': left_objp,
                         'rightmirror': rightmirror_imgp,
                         'directright': directright_imgp,
                         'right_objp': right_objp}


    return stereo_cal_points, matched_points_metadata


def match_points_in_charuco_row(merged_row, objp, mirror_view):
    imgp_direct = merged_row['dir']['corners']
    imgp_mirror = merged_row[mirror_view]['corners']

    # if there is only one identified point in one (or both) of the views, the array dimensions get messed up.
    # code below insures the output will be n x 1 x 2 where n is the number of points
    imgp_direct = np.reshape(imgp_direct, (-1, 1, 2))
    imgp_mirror = np.reshape(imgp_mirror, (-1, 1, 2))

    if np.shape(merged_row['dir']['ids'])[0] == 1:
        direct_ids = merged_row['dir']['ids'][0]
    else:
        direct_ids = np.squeeze(merged_row['dir']['ids'])
    mirror_ids = np.squeeze(merged_row[mirror_view]['ids'])

    # make sure points with the same id's are matched
    matched_direct_idx = []
    matched_mirror_idx = []

    sorted_mirror_imgp = []
    sorted_direct_imgp = []
    sorted_corner_idx = []
    sorted_objp = []

    for d_id_idx, d_id in enumerate(direct_ids):
        mirror_id_idx = np.where(mirror_ids == d_id)[0]

        if len(mirror_id_idx) == 1:
            # there is a matched point in the left view for this point in the direct view
            matched_direct_idx.append(d_id_idx)
            matched_mirror_idx.append(mirror_id_idx[0])
            sorted_corner_idx.append(d_id)

            sorted_direct_imgp.append(imgp_direct[matched_direct_idx[-1]])
            sorted_mirror_imgp.append(imgp_mirror[matched_mirror_idx[-1]])
            sorted_objp.append(objp[d_id])

    sorted_direct_imgp = np.array(sorted_direct_imgp)
    sorted_mirror_imgp = np.array(sorted_mirror_imgp)
    sorted_objp = np.array(sorted_objp)

    # sorted_corner_idx probably isn't necessary, but may be helpful for troubleshooting
    return sorted_direct_imgp, sorted_mirror_imgp, sorted_objp, sorted_corner_idx



def select_correct_E_mirror(R1, R2, T, pts1, pts2, mtx):

    # construct the four possible solutions
    rot = np.empty((4, 3, 3))
    t = np.empty((4, 3))

    num_pts = np.shape(pts1)[0]
    if np.shape(pts2)[0] != num_pts:
        print('pts1 and pts2 have different numbers of points')
        return None

    rot[0, :, :] = R1
    rot[1, :, :] = R2
    rot[2, :, :] = R1
    rot[3, :, :] = R2

    t[0, :] = np.squeeze(T)
    t[1, :] = np.squeeze(T)
    t[2, :] = np.squeeze(-T)
    t[3, :] = np.squeeze(-T)

    t = np.expand_dims(t, 1)

    # convert pts to homogeneous coordinates
    pts1_norm = cvb.normalize_points(pts1, mtx)
    pts2_norm = cvb.normalize_points(pts2, mtx)

    x3D = np.empty((4, num_pts, 4))
    # all_pts = np.array([np.squeeze(pts1), np.squeeze(pts2)])
    for ii in range(4):
        # create projection matrices
        P1 = np.eye(N=3, M=4)
        P2 = np.hstack((rot[ii, :, :], t[ii, :, :].T))
        # wp, rp = cvb.triangulate_points()

        x3D[ii, :, :] = cv2.triangulatePoints(P1, P2, pts1_norm, pts2_norm).T


        # points4D = cv2.triangulatePoints(projMatr1, projMatr2, pts_ud[0], pts_ud[1])
        # world_points = np.squeeze(cv2.convertPointsFromHomogeneous(points4D.T))
        #
        #
        # worldpoints = np.squeeze(cv2.convertPointsFromHomogeneous(points4D.T))

    correct = None
    depth = np.empty((4, 2))
    for ii in range(4):
        # compute the depth and sum the signs
        depth[ii, 0] = np.sum(np.sign(cvb.depth_of_points(x3D[ii, :, :], np.eye(3), np.zeros((1, 3)))))
        depth[ii, 1] = np.sum(np.sign(cvb.depth_of_points(x3D[ii, :, :], rot[ii, :, :], t[ii, :, :])))

        if depth[ii, 0] > 0 and depth[ii, 1] < 0:
            # the correct pair of rotation matrix and translation vector should have all points in front of the real
            # camera and behind the virtual (mirror) camera
            correct = ii

    if correct is None:
        print('No projection matrix has all triangulated points in front of both cameras')
        c_rot = None
        c_t = None
    else:
        c_rot = rot[correct, :, :]
        c_t = t[correct, :, :]

    return c_rot, c_t, correct


def mirror_stereo_cal(stereo_cal_points, cam_intrinsics, view_names=[['directleft', 'leftmirror'], ['directright', 'rightmirror']], max_dist_from_epiline=5):

    view_keys = list(stereo_cal_points.keys())
    for view_key in view_keys:
        if view_key in ['leftmirror', 'left_mirror', 'lm']:
            lm_key = view_key
        elif view_key in ['rightmirror', 'right_mirror', 'rm']:
            rm_key = view_key
        elif view_key in ['direct', 'dir']:
            dir_key = view_key

    # calculate fundamental matrices for each view
    F = np.empty((3, 3, 2))
    if stereo_cal_points[lm_key] is None:
        F[:, :, 0].fill(np.nan)
    else:
        Finit = cvb.fund_matrix_mirror(stereo_cal_points['directleft'], stereo_cal_points['leftmirror'])
        F[:, :, 0], inliers_left = cvb.refine_fundamental_matrix(Finit, stereo_cal_points['directleft'], stereo_cal_points['leftmirror'], max_dist_from_epiline=max_dist_from_epiline)

    if stereo_cal_points[rm_key] is None:
        F[:, :, 1].fill(np.nan)
    else:
        Finit = cvb.fund_matrix_mirror(stereo_cal_points['directright'], stereo_cal_points['rightmirror'])
        F[:, :, 1], inliers_right = cvb.refine_fundamental_matrix(Finit, stereo_cal_points['directright'],
                                                            stereo_cal_points['rightmirror'], max_dist_from_epiline=max_dist_from_epiline)

    # calculate essential matrices
    E = np.empty((3, 3, 2))
    c_rot = np.empty((3, 3, 2))
    c_t = np.empty((3, 2))
    # P2 = np.empty((3, 4, 2))
    for i_view in range(2):
        if np.isnan(F[0, 0, i_view]).any():
            temp = np.empty((3, 3))
            temp.fill(np.nan)

            E[:, :, i_view] = temp
            c_rot[:, :, i_view] = temp

            temp = np.empty(3)
            temp.fill(np.nan)
            c_t[:, i_view] = temp

        else:
            E[:, :, i_view] = np.linalg.multi_dot((cam_intrinsics['mtx'].T, F[:, :, i_view], cam_intrinsics['mtx']))

            # _, R[:, :, i_view], T[:, i_view], _ = cv2.recoverPose(E[:, :, i_view],
            #                                                 stereo_cal_points[view_names[i_view][0]],
            #                                                 stereo_cal_points[view_names[i_view][1]],
            #                                                 cam_intrinsics['mtx'])
            R1, R2, T = cv2.decomposeEssentialMat(E[:, :, i_view])
            c_rot[:, :, i_view], c_t[:, i_view], correct = select_correct_E_mirror(R1, R2, T, stereo_cal_points[view_names[i_view][0]], stereo_cal_points[view_names[i_view][1]], cam_intrinsics['mtx'])

            t_mat = np.expand_dims(c_t[:, i_view], 1)
        # P2[:, :, i_view] = np.hstack((c_rot[:, :, i_view], t_mat))

    return E, F, c_rot, c_t, inliers_left, inliers_right


def calc_3d_gridspacing_checkerboard(pts3d, board_size):

    num_col_spacings = (board_size[0] - 1) * board_size[1]
    num_row_spacings = (board_size[1] - 1) * board_size[0]

    grid_spacings_per_frame = num_row_spacings + num_col_spacings

    # assume pts3d is a m x 3 where m is the number of points
    num_pts = np.shape(pts3d)[0]
    pts_per_img = np.prod(board_size)
    num_img = int(num_pts / pts_per_img)

    all_dist_start_idx = 0
    distances_per_frame = int(pts_per_img * (pts_per_img - 1) / 2)
    total_distances = num_img * distances_per_frame
    total_grid_spacings = num_img * grid_spacings_per_frame
    all_distances = np.empty(total_distances)
    for i_img in range(num_img):

        start_frame_pt = i_img * pts_per_img
        last_frame_pt = start_frame_pt + pts_per_img
        for i_pt in range(start_frame_pt, last_frame_pt):

            axes_diffs = pts3d[i_pt, :] - pts3d[i_pt + 1:last_frame_pt, :]
            new_distances = np.linalg.norm(axes_diffs, ord=None, axis=1)

            all_distances[all_dist_start_idx:all_dist_start_idx + len(new_distances)] = new_distances

            all_dist_start_idx += len(new_distances)

    all_distances = np.sort(all_distances)
    grid_spacing = all_distances[:total_grid_spacings]

    return grid_spacing


def calc_3d_scale_factor(pts1, pts2, mtx, rot, t, matched_points_metadata, board):
    '''
    
    :param pts1:
    :param pts2:
    :param mtx:
    :param rot:
    :param t:
    :param matched_points_metadata:
    :param board:
    :return:
    '''

    if np.isnan(rot).any():
        scale_factor = np.nan
        return scale_factor

    P2 = cvb.P_from_RT(rot, t)
    num_pts = np.shape(pts1)[0]

    pts1_norm = cvb.normalize_points(pts1, mtx).T
    pts2_norm = cvb.normalize_points(pts2, mtx).T

    camera_mats = np.zeros((3, 4, 2))
    camera_mats[:, :, 0] = np.eye(3, 4)
    camera_mats[:, :, 1] = P2

    pts3d = np.zeros((num_pts, 3))

    for i_pt in range(num_pts):
        pts_match = np.vstack((pts1_norm[i_pt, :], pts2_norm[i_pt, :]))

        pts3d[i_pt, :] = cvb.multiview_ls_triangulation(pts_match, camera_mats)


    # calculate grid spacing for 3d reconstructed points from normalized coordinates
    if type(board) is Checkerboard:
        gridspacing = calc_3d_gridspacing_checkerboard(pts3d, board.get_size())
        mean_spacing = np.mean(gridspacing)
        scale_factor = board.get_square_length() / mean_spacing
    elif type(board) is CharucoBoard:
        # need to figure out how many points were matched for each image, and what the spacing should be between the points

        corners_start_idx = 0
        objp = board.get_object_points()
        frame_scale_factors = []
        for frame_ptids in matched_points_metadata['ptids']:
            num_frame_pts = len(frame_ptids)
            if num_frame_pts == 1:
                # can't get scale from a single point
                corners_start_idx += 1
            else:
                # find all pairwise combinations of points in this frame and the real distances between them
                # this requires knowledge of how points are arranged numerically in the grid; but this should be available
                # in the boards object
                frame_pts3d = pts3d[corners_start_idx:corners_start_idx + num_frame_pts, :]
                frame_scale_factors.append(pt3d_dist_ratios(frame_pts3d, frame_ptids, objp))

                corners_start_idx += num_frame_pts

        scale_factor = np.mean(frame_scale_factors)

    return scale_factor


def pt3d_dist_ratios(pts3d, ptids, objp):

    # find all pairwise combinations of points
    num_frame_pts = len(ptids)
    scale_factors = []
    for i_pt_a in range(num_frame_pts - 1):
        pt3d_a = pts3d[i_pt_a, :]
        for i_pt_b in range(i_pt_a + 1, num_frame_pts):
            pt3d_b = pts3d[i_pt_b, :]

            # calculate distance between 3d point a and 3d point b
            dist_3d = np.linalg.norm(pt3d_a - pt3d_b)
            dist_objp = np.linalg.norm(objp[ptids[i_pt_a], :] - objp[ptids[i_pt_b], :])
            scale_factors.append(dist_objp / dist_3d)

    mean_scaling = np.mean(scale_factors)

    return mean_scaling

def test_board_reconstruction(pts1, pts2, mtx, rot, t, board):

    # todo: if rot is a vector, convert to matrix
    if np.ndim(np.squeeze(rot)) == 1:
        # this is a rotation vector, not a matrix
        rot, _ = cv2.Rodrigues(rot)

    P1 = np.eye(N=3, M=4)
    P2 = cvb.P_from_RT(rot, t)
    num_pts = np.shape(pts1)[0]

    pts1_norm = cvb.normalize_points(pts1, mtx).T
    pts2_norm = cvb.normalize_points(pts2, mtx).T
    # wp, rp = cvb.triangulate_points()

    x3D = cv2.triangulatePoints(P1, P2, pts1_norm.T, pts2_norm.T).T
    x3D_nhom = np.zeros((num_pts, 3))
    for ii in range(3):
        x3D_nhom[:, ii] = x3D[:,ii] / x3D[:,3]

    camera_mats = np.zeros((3, 4, 2))
    camera_mats[:, :, 0] = np.eye(3, 4)
    camera_mats[:, :, 1] = cvb.P_from_RT(rot, t)

    pts3d = np.zeros((num_pts, 3))
    # wpts3d_Kinv = np.zeros((num_pts, 3))
    # wpts3d_K = np.zeros((num_pts, 3))

    for i_pt in range(num_pts):
        pts_match = np.vstack((pts1_norm[i_pt,:], pts2_norm[i_pt, :]))

        pts3d[i_pt, :] = cvb.multiview_ls_triangulation(pts_match, camera_mats)

    calc_3d_gridspacing(pts3d, board.get_size())

    Kinv = np.linalg.inv(mtx)
    wpts3d_Kinv = np.matmul(Kinv, pts3d.T).T
    wpts3d_K = np.matmul(mtx, pts3d.T).T

#todo: figure out the right way to pull out real-world coordinates
    fig1 = plt.figure()
    ax = plt.axes(projection='3d')
    ax.scatter(x3D_nhom[:63, 0], x3D_nhom[:63, 1], x3D_nhom[:63, 2])
    ax.scatter(pts3d[:63, 0], pts3d[:63, 1], pts3d[:63, 2])
    # ax.scatter(wpts3d_Kinv[:63, 0], wpts3d_Kinv[:63, 1], wpts3d_Kinv[:63, 2])
    ax.invert_yaxis()

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title('mutliplied by K')

    #
    # fig2 = plt.figure()
    # ax = plt.axes(projection='3d')
    # ax.scatter(x3D_nhom[:63, 0], x3D_nhom[:63, 1], x3D_nhom[:63, 2])
    # # ax.scatter(pts3d[:63, 0], pts3d[:63, 1], pts3d[:63, 2])
    # # ax.scatter(wpts3d_K[:63, 0], wpts3d_K[:63, 1], wpts3d_K[:63, 2])
    # ax.invert_yaxis()
    #
    # ax.set_xlabel('x')
    # ax.set_ylabel('y')
    # ax.set_zlabel('z')
    # ax.set_title('mutliplied by Kinv')

    plt.show()
    pass


def overlay_merged_on_calibration_video(merged, cam_intrinsics, full_calib_vid_name):
    vid_folder, vid_name = os.path.split(full_calib_vid_name)
    labeledvids_folder = os.path.join(vid_folder, 'labeled_vids')
    if not os.path.exists(labeledvids_folder):
        os.makedirs(labeledvids_folder)
    labeled_vid_name = vid_name.replace('.avi', '_labeled_merged.avi')
    labeled_vid_name = os.path.join(labeledvids_folder, labeled_vid_name)

    cv_cap = cv2.VideoCapture(full_calib_vid_name)
    n_frames = int(cv_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cv_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cv_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cv_cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    cv_out = cv2.VideoWriter(labeled_vid_name, fourcc, fps, (w, h))

    mtx = cam_intrinsics['mtx']
    dist = cam_intrinsics['dist']

    # create a list of framenums with identified points
    frames_with_identified_points = []
    for merged_row in merged:
        keys = list(merged_row.keys())
        frames_with_identified_points.append(merged_row[keys[0]]['framenum'])

    for i_frame in range(n_frames):
        # overlay points
        row_idx = [0, 0, 0]
        ret, img = cv_cap.read()
        if not ret:
            break
        img_ud = cv2.undistort(img, mtx, dist)
        # fig = plt.figure()
        # ax = fig.add_subplot()

        if i_frame in frames_with_identified_points:
            # find which merged row this is
            for i_mr, mr in enumerate(merged):
                if list(mr.items())[0][1]['framenum'] == i_frame:
                    for merged_view in list(mr.items()):
                        corners = merged_view[1]['corners']
                        ids = np.squeeze(merged_view[1]['ids'])
                        n_corners = np.shape(corners)[0]
                        for ii in range(n_corners):
                            text_loc = (int(corners[ii, 0, 0]), int(corners[ii, 0, 1]))
                            id = ids[ii]
                            cv2.putText(img_ud, '{:d}'.format(id), text_loc, fontFace=cv2.FONT_HERSHEY_PLAIN, fontScale=1.0,
                                        color=(0, 0, 255))
                            cv2.circle(img_ud, (int(corners[ii, 0, 0]), int(corners[ii, 0, 1])),
                                       radius=4, color=(0, 0, 255), thickness=-1)
                    break

        cv_out.write(img_ud)

    cv_cap.release()
    cv_out.release()


def overlay_rows_on_calibration_video(calibration_data, full_calib_vid_name, board):
    '''

    :param calibration_data:
    :param full_calib_vid_name: path to the calibration video
    :param board: anipose board object
    :return:
    '''
    vid_folder, vid_name = os.path.split(full_calib_vid_name)
    labeledvids_folder = os.path.join(vid_folder, 'labeled_vids')
    if not os.path.exists(labeledvids_folder):
        os.makedirs(labeledvids_folder)
    labeled_vid_name = vid_name.replace('.avi', '_labeled.avi')
    labeled_vid_name = os.path.join(labeledvids_folder, labeled_vid_name)
    # if os.path.exists(labeled_vid_name):
    #     return

    all_rows = calibration_data['all_rows']
    n_cams = len(all_rows)
    cv_cap = cv2.VideoCapture(full_calib_vid_name)
    n_frames = int(cv_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cv_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cv_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cv_cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    cv_out = cv2.VideoWriter(labeled_vid_name, fourcc, fps, (w, h))

    mtx = calibration_data['cam_intrinsics']['mtx']
    dist = calibration_data['cam_intrinsics']['dist']
    cam_names = calibration_data['cgroup_3view'].get_names()
    merged = merge_rows(all_rows, cam_names=cam_names)

    # create a list of framenums with identified points
    frames_with_identified_points = []
    for merged_row in merged:
        keys = list(merged_row.keys())
        frames_with_identified_points.append(merged_row[keys[0]]['framenum'])

    n_frames_with_views = np.zeros(4)
    for i_frame in range(n_frames):
        # overlay points
        row_idx = [0, 0, 0]
        ret, img = cv_cap.read()
        if not ret:
            break
        img_ud = cv2.undistort(img, mtx, dist)
        # fig = plt.figure()
        # ax = fig.add_subplot()

        for i_view, rows in enumerate(all_rows):
            frame_nums = np.array([(i_row, row['framenum']) for i_row, row in enumerate(rows)])
            try:
                frame_row_idx = frame_nums[frame_nums[:,1]==i_frame,0][0]
            except:
                # there aren't data for this frame
                frame_row_idx = None
            row_idx[i_view] = frame_row_idx

        # try:
        merged_row = None
        # merged_row = next(filter(lambda x: x['dir']['framenum'] == i_frame, merged), None)
        for test_row in merged:
            # todo: this should be modified to check 1) if the current frame is represented in merged, and 2) if it is,
            # are there at least 2 views for triangulation?
            if list(test_row.items())[0][1]['framenum'] == i_frame:
                n_valid_views = len(test_row.keys())
                n_frames_with_views[n_valid_views] += 1
                if n_valid_views > 1:
                    merged_row = test_row
                    break
            # if 'dir' in list(test_row.keys()):
            #     if test_row['dir']['framenum'] == i_frame:
            #         merged_row = test_row
            #         break
        if merged_row is None:
            projected_pts = None
        else:
            merged_pts = match_2d_merged_pts(merged_row, cam_names, board=board, pt_type='corners')
            try:
                pts3d = calibration_data['cgroup_3view'].triangulate(merged_pts, undistort=False, progress=False)
                projected_pts = calibration_data['cgroup_3view'].project(pts3d)
            except:
                # if hasn't been calibrated yet
                projected_pts = None
        # except:
        #     # this should mean that there was no row with the current frame (i_frame) available in the direct view
        #     projected_pts = None

        for i_view, rows in enumerate(all_rows):
            if not row_idx[i_view] is None:
                frame_row = rows[row_idx[i_view]]
                for ii, id in enumerate(np.squeeze(frame_row['ids'])):
                    # try:
                    #     plt.text(frame_row['corners'][ii, 0, 0], frame_row['corners'][ii, 0, 1],
                    #              '{:d}'.format(id), c='r', fontsize='medium')
                    # except:
                    #     pass
                    text_loc = (int(frame_row['corners'][ii, 0, 0]), int(frame_row['corners'][ii, 0, 1]))
                    cv2.putText(img_ud, '{:d}'.format(id), text_loc, fontFace=cv2.FONT_HERSHEY_PLAIN, fontScale=1.0, color=(0, 0, 255))
                    cv2.circle(img_ud, (int(frame_row['corners'][ii, 0, 0]), int(frame_row['corners'][ii, 0, 1])), radius=4, color=(0, 0, 255), thickness=-1)
            if projected_pts is not None:
                for ii in range(np.shape(projected_pts)[1]):
                    if not np.isnan(projected_pts[i_view, ii, 0]):
                        cv2.circle(img_ud, (int(projected_pts[i_view, ii, 0]), int(projected_pts[i_view, ii, 1])),
                                   radius=2, color=(255, 0, 0), thickness=-1)
        try:
            cv_out.write(img_ud)
        except:
            pass
        # frame_name = '{:04d}.jpg'.format(i_frame)
        # frame_name = os.path.join(temp_folder, frame_name)

        # plt.savefig(frame_name)
        # ax.imshow(img_ud)
        # plt.close(fig)

    # check_detections()
    cv_cap.release()
    cv_out.release()


def match_2d_merged_pts(merged_row, cam_names, board=None, pt_type='corners'):

    n_cams = len(cam_names)
    row_keys = list(merged_row.keys())
    if board is None:
        max_pts = max([merged_row[key]['ids'] for key in row_keys])
    else:
        if isinstance(board, Checkerboard):
            max_pts = np.prod([board.squaresX, board.squaresY])
        else:
            max_pts = board.total_size

    frame_pts = np.empty((n_cams, max_pts, 2))
    frame_pts[:] = np.nan

    for i_cam, cam_name in enumerate(cam_names):
        if cam_name in row_keys:
            # frame_pts[i_cam, merged_row[cam_name]['ids'], :] = merged_row[cam_name][pt_type][merged_row[cam_name]['ids'], 0, :]
            try:
                frame_pts[i_cam, merged_row[cam_name]['ids'], :] = np.squeeze(merged_row[cam_name][pt_type])
            except:
                frame_pts[i_cam, merged_row[cam_name]['ids'], :] = merged_row[cam_name][pt_type]

    return frame_pts


def remove_outlier_imgp(imgp, F, max_dist_from_epiline=5):

    # first look at all points visible in the direct view and left mirror
    lm_dist_from_epilines = cvb.dist_from_epilines(F[:, :, 0], imgp[0, :, :], imgp[1, :, :])
    rm_dist_from_epilines = cvb.dist_from_epilines(F[:, :, 1], imgp[0, :, :], imgp[2, :, :])

    lm_outliers = lm_dist_from_epilines > max_dist_from_epiline
    rm_outliers = rm_dist_from_epilines > max_dist_from_epiline
    imgp[1, lm_outliers, :] = np.nan
    imgp[2, rm_outliers, :] = np.nan

    # eliminate any imgp with only one valid point
    n_valid_pts_per_match = np.sum(~np.isnan(imgp[:,:,0]), axis=0)
    valid_combos = n_valid_pts_per_match > 1

    new_imgp = imgp[:, valid_combos, :]

    return new_imgp, valid_combos


def calibrate_mirror_views(cropped_vids, cam_intrinsics, board, cam_names, parent_directories, session_row, calibration_pickle_name, is2sided=False,
                           full_calib_vid_name=None, view_names=[['directleft', 'leftmirror'], ['directright', 'rightmirror']], init_extrinsics=True, max_dist_from_epiline=5, verbose=True):
    CALIBRATION_FLAGS = cv2.CALIB_FIX_PRINCIPAL_POINT + cv2.CALIB_ZERO_TANGENT_DIST + cv2.CALIB_FIX_ASPECT_RATIO + cv2.CALIB_USE_INTRINSIC_GUESS

    # dest_folder = navigation_utilities.cal_frames_folder_from_cal_vids_name(full_calib_vid_name)
    # crop_videos.write_video_frames(full_calib_vid_name, img_type='.jpg')
    # return None, None
    if os.path.exists(calibration_pickle_name):
        # calibration_data = skilled_reaching_io.read_pickle(calibration_pickle_name)
        calibration_data = pd.read_pickle(calibration_pickle_name)
        cgroup = calibration_data['cgroup']
        # working here... check to see if there is a .csv file with points in it for all 3 views; if so, load them and use them for bundle adjustment
        if 'cgroup_3view' in calibration_data.keys():
            # overlay_rows_on_calibration_video(calibration_data, full_calib_vid_name, board)
            cgroup = calibration_data['cgroup_3view']

            # if ('cgroup_3view' in calibration_data.keys()) and ('cgroup_dlc' not in calibration_data.keys()):
                # check to see if there is deeplabcut point identification for this session
                # skilled_reaching_calibration.refine_calibration_from_deeplabcut(calibration_pickle_name, parent_directories)
            return cgroup, None
        # else:
        #     pass
    else:
        cgroup = CameraGroup.from_names(cam_names, fisheye=False)
        for camera in cgroup.cameras:
            camera.set_camera_matrix(cam_intrinsics['mtx'])
            camera.set_distortions([np.zeros(5)])
        calibration_data = {'cam_intrinsics': cam_intrinsics,
                            'cgroup': cgroup,
                            'session_row': session_row,
                            'scale_factors': np.zeros(2),
                            'F': None,
                            'E': None,
                            'intrinsics_initialized': True,
                            'estimated_poses': False,
                            'extrinsics_initialized': False,
                            'bundle_adjust_completed': False}
    mirror_board = skilled_reaching_calibration.mirror_board_from_df(session_row)
    # get_rows_cropped_vids will
    #  1. detect the checkerboard/charuco board points
    #  2. undistort points in the full original reference frame, then move them back into the cropped
    #      video, then flip them left-right if in a mirror view
    if 'all_rows' not in calibration_data.keys():
        all_rows = get_rows_cropped_vids(cropped_vids, cam_intrinsics, mirror_board, parent_directories, cgroup, is2sided=is2sided, full_calib_vid_name=full_calib_vid_name)

        for i, (row, cam) in enumerate(zip(all_rows, cgroup.cameras)):
            # need to make sure the cameras are in the right order; this should have been checked in the code above
            all_rows[i] = checkerboard_estimate_pose_rows(cam, row, mirror_board)
        calibration_data['all_rows'] = all_rows
        # skilled_reaching_io.write_pickle(calibration_pickle_name, calibration_data)
    else:
        all_rows = calibration_data['all_rows']
        for i, (row, cam) in enumerate(zip(all_rows, cgroup.cameras)):
            # need to make sure the cameras are in the right order; this should have been checked in the code above
            all_rows[i] = mirror_board.estimate_pose_rows(cam, row)
        calibration_data['all_rows'] = all_rows

    # at this point, should save the camera groups/boards in a .pickle file so don't have to detect the boards each time
    # also, once saved, write something to verify that the points are what I think they are

    # calculate the fundamental matrices for direct-->left mirror and direct-->right mirror
    merged = merge_rows(all_rows, cam_names=cam_names)
    overlay_merged_on_calibration_video(merged, cam_intrinsics, full_calib_vid_name)
    stereo_cal_points, matched_points_metadata = collect_matched_mirror_points(merged, mirror_board)
    # if calibration_data['E'] is None:
    # stereo_cal_points are undistorted (this occurs in get_rows_cropped_vids)
    try:
        E, F, rot, t, inliers_left, inliers_right = mirror_stereo_cal(stereo_cal_points, cam_intrinsics, view_names=view_names,
                                                                      max_dist_from_epiline=max_dist_from_epiline)
    except:
        # return cgroup, None
        pass

    calibration_data['E'] = E
    calibration_data['F'] = F

    # if not calibration_data['extrinsics_initialized']:
    rvecs = [[0., 0., 0.]]
    cam_t = [[0., 0., 0.]]
    scale_factors = np.zeros(2)

    for i_view in range(2):
        cam_rvec, _ = cv2.Rodrigues(rot[:, :, i_view])
        rvecs.append(cam_rvec)

        scale_factors[i_view] = calc_3d_scale_factor(stereo_cal_points[view_names[i_view][0]],
                                                    stereo_cal_points[view_names[i_view][1]], cam_intrinsics['mtx'],
                                                    rot[:, :, i_view], t[:, i_view], matched_points_metadata[i_view], mirror_board)

        cam_t.append(t[:, i_view] * scale_factors[i_view])
    calibration_data['scale_factors'] = scale_factors

    cgroup.set_rotations(rvecs)
    cgroup.set_translations(cam_t)

    calibration_data['cgroup'] = cgroup
    calibration_data['extrinsics_initialized'] = True

    pts_3view = collect_3view_pts(full_calib_vid_name, calibration_data)
    if pts_3view is not None:
        cgroup_old = copy.deepcopy(cgroup)
        # cgroup2 = copy.deepcopy(cgroup)
        cgroup_3view = copy.deepcopy(cgroup)
        # cgroup_3view2 = copy.deepcopy(cgroup)

        # need to modify extract_points so that outlier points are excluded from bundle adjustment
        try:
            imgp, extra = extract_points(merged, mirror_board, cam_names=cam_names, min_cameras=2)
        except:
            pass
        imgp, valid_matches = remove_outlier_imgp(imgp, F, max_dist_from_epiline=max_dist_from_epiline)
        extra['objp'] = extra['objp'][valid_matches, :]
        extra['ids'] = extra['ids'][valid_matches]
        extra['rvecs'] = extra['rvecs'][:, valid_matches, :]
        extra['tvecs'] = extra['tvecs'][:, valid_matches, :]

        # if not calibration_data['bundle_adjust_completed']:
            # if one of the views couldn't be calibrated, skip bundle adjustment for now
        if not np.isnan(calibration_data['E']).any():
            # error = cgroup.bundle_adjust_iter_fixed_dist(imgp, extra, verbose=verbose)
            # error = cgroup.bundle_adjust_iter_fixed_intrinsics(imgp, extra, verbose=verbose)
            try:
                error = cgroup.bundle_adjust_iter_fixed_intrinsics_and_cam0(imgp, extra, verbose=verbose, use_jac_sparsity=True)
            except:
                pass
            # error2 = cgroup2.bundle_adjust_iter_fixed_intrinsics(imgp, extra, verbose=verbose)
            # error_3view = cgroup_3view.bundle_adjust_iter_fixed_intrinsics_and_cam0(pts_3view, extra=None, verbose=verbose, use_jac_sparsity=True)
            try:
                error_3view = cgroup_3view.bundle_adjust_iter_fixed_intrinsics_and_cam0(pts_3view, extra=None, verbose=verbose, use_jac_sparsity=False)
            except:
                pass
            # using the full Jacobian works better for points visible in all 3 views empirically, and doesn't make the
            # computations too long because the number of points is small
            calibration_data['cgroup'] = cgroup
            calibration_data['cgroup_3view'] = cgroup_3view
            # calibration_data['cgroup_3view_jsnone'] = cgroup_3view2
            calibration_data['cgroup_old'] = cgroup_old
            calibration_data['error'] = error
            try:
                calibration_data['error_3view'] = error_3view
            except:
                calibration_data['error_3view'] = None
            # calibration_data['error_3view_jsnone'] = error_3view_jsnone
            calibration_data['bundle_adjust_completed'] = True

            overlay_rows_on_calibration_video(calibration_data, full_calib_vid_name, board)

        else:
            # todo: manually calibrate if automatic detection didn't work
            error = None
    else:
        print('corner clicks not completed for {}'.format(os.path.basename(full_calib_vid_name)))
        cgroup = calibration_data['cgroup']
        try:
            error = calibration_data['error']
        except:
            error = None

    skilled_reaching_io.write_pickle(calibration_pickle_name, calibration_data)

    return cgroup, error

    # code to test the 3d reconstructions
    # i_view = 0
    # rot = cgroup.cameras[i_view + 1].get_rotation()
    # t = cgroup.cameras[i_view + 1].get_translation()
    # test_board_reconstruction(stereo_cal_points[view_names[i_view][0]], stereo_cal_points[view_names[i_view][1]], cam_intrinsics['mtx'], rot, t, board)

    # imgp, extra = extract_points(merged, board, cam_names=cam_names, min_cameras=2)
    #
    #
    #
    # # initialize the intrinsic matrix and distortion coefficients (should be all zeros) for each view
    # if not calibration_data['intrinsics_initialized']:
    #     print('initializing camera matrices...')
    #     expected_cam_idx = 0
    #     for rows, cropped_vid in zip(all_rows, cropped_vids):
    #         # get intrinsics for each camera
    #         # figure out which camera this is
    #         this_cam = None
    #         for i_cam, cam_name in enumerate(cgroup.get_names()):
    #             if cam_name in cropped_vid:
    #                 this_cam = cam_name
    #                 cam_idx = i_cam
    #                 if cam_idx != expected_cam_idx:
    #                     # error handling here for the cameras not being in the same order as the videos
    #                     error('cropped video names and cameras are not in the same order')
    #                 expected_cam_idx += 1
    #                 break
    #         if this_cam is None:
    #             # error handling here for no camera corresponding to this video
    #             error('no camera corresponding to {}'.format(cropped_vid))
    #
    #         cap = cv2.VideoCapture(cropped_vid)
    #         w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    #         h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    #         size = (w, h)
    #         cap.release()
    #
    #         cgroup.cameras[cam_idx].set_size(size)
    #         # initialize the intrinsic matrix for the cropped view
    #         # distortion coefficients should be zero - points should already be undistorted
    #         objp, imgp = board.get_all_calibration_points(rows)
    #         mixed = [(o, i) for (o, i) in zip(objp, imgp) if len(o) >= 7]
    #         try:
    #             objp, imgp = zip(*mixed)
    #         except:
    #             pass
    #         matrix = cv2.initCameraMatrix2D(objp, imgp, tuple(size))
    #         # mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objp, imgp, size, matrix, np.zeros((1,5)), flags=CALIBRATION_FLAGS)
    #
    #         cgroup.cameras[cam_idx].set_camera_matrix(matrix)
    #         cgroup.cameras[cam_idx].set_distortions(np.zeros((1,5)))   # because all points should already be undistorted
    #
    #     calibration_data['cgroup'] = cgroup
    #     calibration_data['intrinsics_initialized'] = True
    #     skilled_reaching_io.write_pickle(calibration_pickle_name, calibration_data)
    #
    # # test to see if poses have already been estimated for each frame
    # if not calibration_data['estimated_poses']:
    #     print('estimating poses...')
    #     for i, (row, cam) in enumerate(zip(all_rows, cgroup.cameras)):
    #         # need to make sure the cameras are in the right order; this should have been checked in the code above
    #         all_rows[i] = board.estimate_pose_rows(cam, row)
    #
    #     calibration_data['all_rows'] = all_rows
    #     calibration_data['estimated_poses'] = True
    #     skilled_reaching_io.write_pickle(calibration_pickle_name, calibration_data)
    #
    # merged = merge_rows(all_rows, cam_names=cam_names)
    # imgp, extra = extract_points(merged, board, cam_names=cam_names, min_cameras=2)
    # '''
    #     extra = {
    #     'objp': objp,
    #     'ids': board_ids,
    #     'rvecs': rvecs,
    #     'tvecs': tvecs
    # }'''
    #
    # if not calibration_data['extrinsics initialized'] and init_extrinsics:
    #     print('initializing extrinsics...')
    #     rtvecs = extract_rtvecs(merged)
    #     if verbose:
    #         pprint(get_connections(rtvecs, cam_names))
    #     try:
    #         rvecs, tvecs = get_initial_extrinsics(rtvecs, cam_names)
    #     except:
    #         pass
    #     cgroup.set_rotations(rvecs)
    #     cgroup.set_translations(tvecs)
    #
    #     calibration_data['cgroup'] = cgroup
    #     calibration_data['extrinsics initialized'] = True
    #     skilled_reaching_io.write_pickle(calibration_pickle_name, calibration_data)
    #
    #
    # # need to look and decide if default parameters in bundle_ajust_iter work well here
    # # don't undistort the points - already done in get_rows_cropped_vids
    # if not calibration_data['bundle_adjust_completed']:
    #     print('calculating bundle adjustment...')
    #     error = cgroup.bundle_adjust_iter_fixed_dist(imgp, extra, verbose=verbose)
    #
    #     calibration_data['error'] = error
    #     calibration_data['cgroup'] = cgroup
    #     calibration_data['bundle_adjust_completed'] = True
    #     skilled_reaching_io.write_pickle(calibration_pickle_name, calibration_data)
    # else:
    #     error = calibration_data['error']
    #
    # return cgroup, error


def checkerboard_estimate_pose_rows(camera, rows, board, max_t=10000):
    valid_rows = np.ones(len(rows), dtype=bool)
    for i_row, row in enumerate(rows):
        rvec, tvec = estimate_pose_points(camera,
                                          row['corners'],
                                          board)
        if tvec is None:
            valid_rows[i_row] = False
        elif any(np.absolute(tvec) > max_t):
            valid_rows[i_row] = False
        else:
            row['rvec'] = rvec
            row['tvec'] = tvec

    rows = [row for row, valid_row in zip(rows, valid_rows) if valid_row]

    return rows


def estimate_pose_points(camera, points, board, ids=None):
    ngood = np.sum(~np.isnan(points)) // 2
    if points is None or ngood < 6:
        return None, None

    n_cols, n_rows = deterimine_cboard_size(points)
    n_points = points.size // 2
    points = np.reshape(points, (n_points, 1, 2))

    K = camera.get_camera_matrix()
    D = camera.get_distortions()

    total_size = n_cols * n_rows
    obj_points = np.zeros((total_size, 3), np.float64)
    obj_points[:, :2] = np.mgrid[0:(n_rows), 0:(n_cols)].T.reshape(-1, 2)
    obj_points *= board.get_square_length()

    if points.shape[0] != obj_points.shape[0]:
        return None, None

    try:
        retval, rvec, tvec, inliers = cv2.solvePnPRansac(obj_points,
                                                         points,
                                                         K,
                                                         D,
                                                         confidence=0.9,
                                                         reprojectionError=30)
        return rvec, tvec

    except:
        print("W: failed to find checkerboard pose in image")
        return None, None



def collect_3view_pts(full_calib_vid_name, calibration_data):

    vid_path, vid_name = os.path.split(full_calib_vid_name)
    calib_metadata = navigation_utilities.parse_camera_calibration_video_name(full_calib_vid_name)
    frames_3view_folder = navigation_utilities.find_3dframes_folder(calib_metadata)
    frames_3view_folder = os.path.join(vid_path, frames_3view_folder)

    if os.path.exists(frames_3view_folder):

        # find .csv files
        csv_test_string = os.path.join(frames_3view_folder, '*.csv')
        csv_list = glob.glob(csv_test_string)

        pts_3view_list = []
        for i_file, csv_file in enumerate(csv_list):
            try:
                csv_metadata = navigation_utilities.parse_frame_csv_name(csv_file)
            except:
                pass
            csv_table = pd.read_csv(csv_file)
            pts_3view_list.append(sort_3view_pts(csv_table, calibration_data, dirview_lims=[300, 1550]))
        try:
            pts_3view = np.concatenate(pts_3view_list, axis=1)
        except:
            pts_3view = None
    else:
        pts_3view = None

    return pts_3view


def sort_3view_pts(csv_3view_table, calibration_data, dirview_lims=[400, 1600]):
    '''

    :param csv_3view_table:
    :param calibration_data:
    :param dirview_lims: 2-element vector containing the left and right edge x-values for the direct view
    :return:
    '''

    X = csv_3view_table['X'].values
    Y = csv_3view_table['Y'].values
    pts = np.vstack((X, Y)).T

    cam_names = calibration_data['cgroup'].get_names()

    # undistort since points were marked on original calibration video
    cam_intrinsics = calibration_data['cam_intrinsics']
    pts_ud = cv2.undistortPoints(pts, cam_intrinsics['mtx'], cam_intrinsics['dist'])
    pts_ud = cvb.unnormalize_points(pts_ud, cam_intrinsics['mtx'])

    pts_3view = match_3view_pts(pts_ud, calibration_data, dirview_lims=dirview_lims)

    return pts_3view


def match_3view_pts(pts_ud, calibration_data, dirview_lims=[400, 1500]):
    cam_names = calibration_data['cgroup'].get_names()
    n_cams = len(cam_names)
    p2ds_dict = dict.fromkeys(cam_names)
    # n_viewpts = np.zeros(n_cams)
    # instead of setting limits for the direct view, try just sorting by x-values
    x_sorted_pts_ud = pts_ud[np.argsort(pts_ud[:, 0]), :]
    pts_per_view = int(np.shape(pts_ud)[0] / n_cams)
    for i_cam, cam in enumerate(cam_names):
        if cam == 'dir':
            # view_bool = np.logical_and(pts_ud[:, 0] > dirview_lims[0], pts_ud[:, 0] < dirview_lims[1])
            idx_lims = [pts_per_view, pts_per_view * 2]
        elif cam == 'lm':
            # view_bool = (pts_ud[:, 0] < dirview_lims[0])
            idx_lims = [0, pts_per_view]
        elif cam == 'rm':
            # view_bool = (pts_ud[:, 0] > dirview_lims[1])
            idx_lims = [pts_per_view * 2, np.shape(pts_ud)[0]]

        # p2ds_dict[cam] = pts_ud[view_bool, :]
        p2ds_dict[cam] = x_sorted_pts_ud[idx_lims[0] : idx_lims[1], :]
        # n_viewpts[i_cam] = np.sum(view_bool)

    # n_matchedpairs = int(min(n_viewpts))
    n_matchedpairs = pts_per_view
    p2ds_array = np.empty((n_cams, n_matchedpairs, 2))
    p2ds_array[:] = np.nan

    try:
        p2ds_array[0, :, :], p2ds_array[1, :, :], _ = match_mirror_points_3views(p2ds_dict['dir'], p2ds_dict['lm'], board=None)
    except:
        pass
    dir_pts, rm_pts, _ = match_mirror_points_3views(p2ds_dict['dir'], p2ds_dict['rm'], board=None)

    # match direct view points matched with right mirror view with the order for the left mirror view
    row_idx = np.zeros(n_matchedpairs, dtype=int)
    for i_dir_pt, dir_pt in enumerate(dir_pts):
        for i_p2ds_dir, p2ds_dir in enumerate(p2ds_array[0,:,:]):
            if np.array_equal(dir_pt, p2ds_dir):
                row_idx[i_dir_pt] = int(i_p2ds_dir)


    p2ds_array[2, : , :] = rm_pts[row_idx, :]

    return p2ds_array




def test_anipose_calibration(session_row, parent_directories):

    calibration_vids_parent = parent_directories['calibration_vids_parent']
    calibration_files_parent = parent_directories['calibration_files_parent']

    mirror_calib_vid_name = session_row.iloc[0]['cal_vid_name_mirrors']
    full_calib_vid_name = navigation_utilities.find_mirror_calibration_video(mirror_calib_vid_name,
                                                                             parent_directories)

    calibration_pickle_name = navigation_utilities.create_calibration_summary_name(full_calib_vid_name, calibration_files_parent)
    if not os.path.exists(calibration_pickle_name):
        print('session has not been calibrated yet')
        return

    calibration_data = skilled_reaching_io.read_pickle(calibration_pickle_name)
    # session_metadata = {
    #                     'ratID': ratID,
    #                     'rat_num': rat_num,
    #                     'date': session_date,
    #                     'task': folder_parts[2],
    #                     'session_num': session_num,
    #                     'current': 0.
    # }
    cgroup = calibration_data['cgroup']
    cam_names = cgroup.get_names()
    num_cams = len(cam_names)
    merged = merge_rows(calibration_data['all_rows'], cam_names=cam_names)
    # imgp, extra = extract_points(merged, calibration_data['mirror_board'], min_cameras=2)

    # loop through frames, see if we can reconstruct the checkerboard
    pts_per_cam = calibration_data['mirror_board'].squaresX * calibration_data['mirror_board'].squaresY
    for rix, row in enumerate(merged):
        frame_pts = np.empty((num_cams, pts_per_cam, 2))
        frame_pts.fill(np.NaN)
        for i_cam, cam in enumerate(cam_names):
            if cam in row.keys():
                frame_pts[i_cam, :, :] = np.squeeze(row[cam]['corners'])
        pts3d = cgroup.triangulate(frame_pts, undistort=False, progress=False)
        """Given an CxNx2 array, this returns an Nx3 array of points,
        where N is the number of points and C is the number of cameras"""

        cols = ['b', 'r', 'g']
        for i_cam in range(num_cams):
            plt.scatter(frame_pts[i_cam,:,0],frame_pts[i_cam,:,1],c=cols[i_cam])
            for i_pt in range(pts_per_cam):
                if not np.isnan(frame_pts[i_cam,i_pt,0]):
                    plt.text(frame_pts[i_cam,i_pt,0], frame_pts[i_cam, i_pt, 1], '{:d}'.format(i_pt), c=cols[i_cam])

        plt.gca().invert_yaxis()
        plt.show()

        pass

    # calibration_toml_name = navigation_utilities.create_calibration_toml_name(full_calib_vid_name,
    #                                                                           calibration_files_parent)
    #
    # cgroup = CameraGroup.load(calibration_toml_name)

    pass


def test_fundamental_matrix(full_calib_vid_name, merged, frame_num, calibration_data, F, lwidth=1):

    cap = cv2.VideoCapture(full_calib_vid_name)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    res, img = cap.read()

    cap.release()

    cam_intrinsics = calibration_data['cam_intrinsics']

    img_ud = cv2.undistort(img, cam_intrinsics['mtx'], cam_intrinsics['dist'])

    w = np.shape(img_ud)[1]   # verify index
    h = np.shape(img_ud)[0]   # verify index

    found_frame_row = False
    for merged_row in merged:
        if 'direct' not in merged_row.keys():
            continue
        if merged_row['direct']['framenum'] == frame_num:
            found_frame_row = True
            break

    if not found_frame_row:
        print('matched points not found for frame {:d}'.format(frame_num))
        pass

    # find epipolar lines
    pts1 = np.squeeze(merged_row['direct']['corners'])
    if 'leftmirror' in merged_row.keys():
        pts2 = np.squeeze(merged_row['leftmirror']['corners'])
        fund_mat = F[:, :, 0]
    elif 'rightmirror' in merged_row.keys():
        pts2 = np.squeeze(merged_row['rightmirror']['corners'])
        fund_mat = F[:, :, 1]

    epilines = cv2.computeCorrespondEpilines(pts1, 1, fund_mat)
    plt.imshow(img_ud)

    line_colors = [[0., 0., 1.],
                   [0., 128. / 255., 1.],
                   [0., 200. / 255., 200. / 255.],
                   [0., 1., 0],
                   [200. / 255., 200. / 255., 0.],
                   [1., 0., 0.],
                   [1., 0., 1.]]

    for i_line, epiline in enumerate(epilines):

        # todo: figure out how to match colors to checkerboard points
        epiline = np.squeeze(epiline)
        edge_pts = cvb.find_line_edge_coordinates(epiline, (w, h))

        if not np.all(edge_pts == 0):
            col_idx = int(i_line / 7.) % 7

            try:
                plt.axline(edge_pts[0, :], edge_pts[1, :], color=line_colors[col_idx])
            except:
                pass
    plt.scatter(pts1[:, 0], pts1[:, 1])
    plt.scatter(pts2[:, 0], pts2[:, 1])

    plt.show()

    return


def check_detections(board, all_rows, cropped_vids, full_calib_vid_name, cam_intrinsics):

    cv_cap = cv2.VideoCapture(full_calib_vid_name)
    i_frame = 51

    cv_cap.set(cv2.CAP_PROP_POS_FRAMES, i_frame)
    res, img = cv_cap.read()

    fig = plt.figure()
    ax = fig.add_subplot()
    ax.imshow(img)

    # overlay points
    row_idx = [0, 0, 0]
    for i_view, rows in enumerate(all_rows):
        frame_nums = np.array([(i_row, row['framenum']) for i_row, row in enumerate(rows)])
        try:
            frame_row_idx = frame_nums[frame_nums[:,1]==i_frame,0][0]
        except:
            # there aren't data for this frame
            frame_row_idx = None
        row_idx[i_view] = frame_row_idx

    for i_view, rows in enumerate(all_rows):
        if not row_idx[i_view] is None:
            frame_row = rows[row_idx[i_view]]
            for ii, id in enumerate(frame_row['ids']):
                plt.text(frame_row['corners'][ii, 0, 0], frame_row['corners'][ii, 0, 1],
                         '{:d}'.format(id[0]), c='r')


    plt.show()
    pass


def find_supporting_lines(pts1, pts2):

    rounded_pts1 = pts1.astype(int)
    rounded_pts2 = pts2.astype(int)
    all_pts = np.vstack((rounded_pts1, rounded_pts2))

    full_cvx_hull = np.squeeze(cv2.convexHull(all_pts))

    full_cvx_hull = np.vstack((full_cvx_hull, full_cvx_hull[0, :]))
    # wrap around so the last point is the same as the first point for processing purposes below

    n_lines_found = 0
    n_hullpts = np.shape(full_cvx_hull)[0]

    cv_pts = np.empty((2, 2))
    cv_pts_round = np.zeros((2, 2), dtype=int)
    supporting_lines = np.zeros((2, 2, 2))
    # each(:,:, p) array contains[x1, y1; x2, y2] coordinates that define the endpoints of a supporting line

    for i_pt, hull_pt in enumerate(full_cvx_hull[:-1, :]):

        cv_pts_round[0, :] = hull_pt
        cv_pts_round[1, :] = full_cvx_hull[i_pt+1, :]

        cv_pts = np.empty((2, 2))

        pts_set = np.zeros(2, dtype=int) - 1
        # which sets (pts1 or pts2) do adjacent points in the convex hull belong to?
        pt_set_match = np.all(rounded_pts1 == cv_pts_round[0, :], axis=1)
        if np.any(pt_set_match):
            # if there is a match between set 1 and the first test point on the convex hull
            pts_set[0] = 1
            idx_in_set = np.where(pt_set_match)[0][0]
            cv_pts[0, :] = pts1[idx_in_set, :]
        else:
            # there must be a match between set 2 and the first test point on the convex hull
            pt_set_match = np.all(rounded_pts2 == cv_pts_round[0, :], axis=1)
            pts_set[0] = 2
            idx_in_set = np.where(pt_set_match)[0][0]
            cv_pts[0, :] = pts2[idx_in_set, :]   # go back to the original point instead of the rounded point

        pt_set_match = np.all(rounded_pts1 == cv_pts_round[1, :], axis=1)
        if np.any(pt_set_match):
            # if there is a match between set 1 and the second test point on the convex hull
            pts_set[1] = 1
            idx_in_set = np.where(pt_set_match)[0][0]
            cv_pts[1, :] = pts1[idx_in_set, :]   # go back to the original point instead of the rounded point
        else:
            # there must be a match between set 2 and the second test point on the convex hull
            pt_set_match = np.all(rounded_pts2 == cv_pts_round[1, :], axis=1)
            pts_set[1] = 2
            idx_in_set = np.where(pt_set_match)[0][0]
            cv_pts[1, :] = pts2[idx_in_set, :]   # go back to the original point instead of the rounded point

        if pts_set[0] != pts_set[1]:
            supporting_lines[n_lines_found, :, :] = cv_pts   # this needs to be redone so that we go back to the original points (not the integers)
            n_lines_found += 1

    # fig = plt.figure()
    # ax = fig.add_subplot()
    #
    # ax.scatter(pts1[:, 0], pts1[:, 1])
    # ax.scatter(pts2[:, 0], pts2[:, 1])
    #
    # ax.plot(supporting_lines[0, :, 0], supporting_lines[0, :, 1])
    # ax.plot(supporting_lines[1, :, 0], supporting_lines[1, :, 1])
    # ax.invert_yaxis()
    # plt.show()

    return supporting_lines


def rows_from_csvs(csv_list, board, cam_intrinsics, cgroup, n_views=3, dirview_lims=[400, 1550]):
    # board_size = np.array(board.get_size())
    calibration_data = {'cam_intrinsics': cam_intrinsics,
                        'cgroup': cgroup
                        }

    jpg_name = csv_list[0].replace('.csv', '.jpg')
    # read in the jpeg to get the image size
    if os.path.exists(jpg_name):
        img = cv2.imread(jpg_name)
        w = np.shape(img)[1]
        h = np.shape(img)[0]
        size = (w, h)
    else:
        size = (2040, 1024)   # hardcode default for now

    all_rows = [[] for i_view in range(n_views)]

    # pts_3view_list = []
    # for i_file, csv_file in enumerate(csv_list):
    #     csv_metadata = navigation_utilities.parse_frame_csv_name(csv_file)
    #     csv_table = pd.read_csv(csv_file)
    #     pts_3view_list.append(sort_3view_pts(csv_table, calibration_data, dirview_lims=[400, 1550]))


    for csv_file in csv_list:
        csv_metadata = navigation_utilities.parse_frame_csv_name(csv_file)
        csv_table = pd.read_csv(csv_file)

        frame_corners = np.array((csv_table['X'], csv_table['Y'])).T
        n_pts = np.shape(frame_corners)[0]

        frame_corners_ud = cv2.undistortPoints(frame_corners, cam_intrinsics['mtx'], cam_intrinsics['dist'])
        frame_corners_ud = cvb.unnormalize_points(frame_corners_ud, cam_intrinsics['mtx'])

        dirview_bool = np.logical_and(frame_corners[:, 0] > dirview_lims[0], frame_corners[:, 0] < dirview_lims[1])
        dir_corners = frame_corners[dirview_bool, :]
        mirr_corners = frame_corners[~dirview_bool, :]

        n_cols, n_rows = deterimine_cboard_size(dir_corners)
        board_size = np.array([n_cols, n_rows])
        pts_per_view = np.prod(board_size)

        objp = np.zeros((pts_per_view, 3), np.float32)
        objp[:, :2] = np.mgrid[0:n_cols, 0:n_rows].T.reshape(-1, 2)
        objp *= board.get_square_length()

        # sorted_frame_pts = sort_3view_pts(csv_table, calibration_data, dirview_lims=[400, 1550])

        # n_views_with_pts = int(n_pts / pts_per_view)

        # assume first pts_per_view points belong to the direct view
        # dir_corners = frame_corners[:pts_per_view, :]
        # mirr_corners = frame_corners[pts_per_view:, :]
        # do the next points belong to the left mirror or right mirror view?
        if mirr_corners[0, 0] < dir_corners[0, 0]:
            # must be the left mirror
            mirror_view_idx = 1
        else:
            mirror_view_idx = 2

        # sorted_dir_corners, sorted_lmirr_corners, sorted_rmirr_corners = match_mirror_csv_points(frame_corners, n_views=3)
        dir_corners, mirr_corners, matched_ids = match_mirror_points(dir_corners, mirr_corners, board)
        if dir_corners is None:
            raise ValueError('could not match points for {}'.format(csv_file))
        # dir_ids and mirr_ids would be the same since the points have been matched
        # rearrange the matched points so that they go left to right, top to bottom in the direct view; right to left and top to bottom in the mirror
        # then the ids should just be 0 to pts_per_view-1
        sorted_dir_corners = np.zeros((pts_per_view, 2))
        sorted_mirr_corners = np.zeros((pts_per_view, 2))
        for i_pt in range(pts_per_view):
            try:
                sorted_dir_corners[i_pt, :] = dir_corners[matched_ids == i_pt, :]
            except:
                pass
            sorted_mirr_corners[i_pt, :] = mirr_corners[matched_ids == i_pt, :]

        dir_corners_ud_norm = cv2.undistortPoints(sorted_dir_corners, cam_intrinsics['mtx'], cam_intrinsics['dist'])
        dir_corners_ud = cvb.unnormalize_points(dir_corners_ud_norm, cam_intrinsics['mtx'])
        dir_corners_ud = np.expand_dims(dir_corners_ud, 1)

        mirr_corners_ud_norm = cv2.undistortPoints(sorted_mirr_corners, cam_intrinsics['mtx'], cam_intrinsics['dist'])
        mirr_corners_ud = cvb.unnormalize_points(mirr_corners_ud_norm, cam_intrinsics['mtx'])
        mirr_corners_ud = np.expand_dims(mirr_corners_ud, 1)

        dir_filled_ud = dir_corners_ud    # not sure what "filled" is, but it seems to work with anipose
        mirr_filled_ud = mirr_corners_ud

        ids = np.arange(pts_per_view)
        dir_row = {'framenum': csv_metadata['framenum'],
                   'corners': dir_corners_ud,
                   'corners_distorted': dir_corners,
                   'filled': dir_filled_ud,
                   'ids': ids,
                   'n_cols': n_cols,
                   'n_rows': n_rows,
                   'objp': objp
                   }
        all_rows[0].append(dir_row)
        mirr_row = {'framenum': csv_metadata['framenum'],
                     'corners': mirr_corners_ud,
                     'corners_distorted': mirr_corners,
                     'filled': mirr_corners_ud,
                     'ids': ids,
                     'n_cols': n_cols,
                     'n_rows': n_rows,
                     'objp': objp
                    }
        all_rows[mirror_view_idx].append(mirr_row)

    return all_rows, size


def get_rows_cropped_2sided_vids(calibration_vid, cam_intrinsics, boards, parent_directories, cgroup, session_row, is2sided=False, skip=1):
    all_rows = []
    # check to see if there is a folder with individual images and a .csv file with points marked in fiji
    # csv_list = navigation_utilities.check_for_calibration_csvs(cropped_vids[0], parent_directories)
    cams = cgroup.get_names()
    n_views = len(cams)
    # if len(csv_list) > 0:
    #     all_rows, size = rows_from_csvs(csv_list, boards, cam_intrinsics, cgroup, n_views=n_views)
    # else:
    for i_cam, cam in enumerate(cams):
        # rows_cam = []
        # orig_cal_vid = navigation_utilities.find_original_calibration_from_cropped_vid(cropped_vid, parent_directories)

        # camera = cgroup.cameras[i_cam]
        rows, size = detect_fullvideo_pts(calibration_vid, cam, cam_intrinsics, boards, session_row, skip=skip)

        # cropped_vid_metadata = navigation_utilities.parse_cropped_calibration_video_name(cropped_vid)
        # undistort the points in the rows list
        # translate points back to full frame, then undistort and unnormalize
        for i_row, row in enumerate(rows):
            if np.shape(row['corners_distorted'])[0] != len(row['ids']):
                continue
            # orig_coord_x = row['corners'][:, :, 0] + cropped_vid_metadata['crop_params'][0]
            # orig_coord_y = row['corners'][:, :, 1] + cropped_vid_metadata['crop_params'][2]
            # orig_coord = np.hstack((orig_coord_x, orig_coord_y))

            # not sure what the difference is between 'filled' and 'corners' in each row dictionary, just trying to make
            # this work with anipose
            # orig_filled_x = row['filled'][:, :, 0] + cropped_vid_metadata['crop_params'][0]
            # orig_filled_y = row['filled'][:, :, 1] + cropped_vid_metadata['crop_params'][2]
            # orig_filled = np.hstack((orig_filled_x, orig_filled_y))

            orig_ud_norm = cv2.undistortPoints(row['corners_distorted'], cam_intrinsics['mtx'], cam_intrinsics['dist'])
            # orig_ud_norm = cv2.undistortPoints(orig_filled, cam_intrinsics['mtx'], cam_intrinsics['dist'])
            corners_ud = cvb.unnormalize_points(orig_ud_norm, cam_intrinsics['mtx'])

            # filled_ud_norm = cv2.undistortPoints(orig_filled, cam_intrinsics['mtx'], cam_intrinsics['dist'])
            # filled_ud = cvb.unnormalize_points(filled_ud_norm, cam_intrinsics['mtx'])
            filled_ud = corners_ud   # not clear on the difference between filled_ud and corners_ud

            corners_ud = np.expand_dims(corners_ud, 1)
            filled_ud = np.expand_dims(filled_ud, 1)

            rows[i_row]['corners'] = copy.deepcopy(corners_ud)
            rows[i_row]['filled'] = filled_ud

        all_rows.append(rows)

    # put in a catch here if the number of points detected is too low
    # check_detections(board, all_rows, cropped_vids, full_calib_vid_name, cam_intrinsics)

    return all_rows


def get_rows_cropped_vids(cropped_vids, cam_intrinsics, board, parent_directories, cgroup, is2sided=False, skip=20, full_calib_vid_name=None):
    all_rows = []
    # check to see if there is a folder with individual images and a .csv file with points marked in fiji
    csv_list = navigation_utilities.check_for_calibration_csvs(cropped_vids[0], parent_directories)
    n_views = len(cropped_vids)
    if len(csv_list) > 0:
        all_rows, size = rows_from_csvs(csv_list, board, cam_intrinsics, cgroup, n_views=n_views)
    else:
        for i_vid, cropped_vid in enumerate(cropped_vids):
            # rows_cam = []
            orig_cal_vid = navigation_utilities.find_original_calibration_from_cropped_vid(cropped_vid, parent_directories)

            # if 'rm' in cropped_vid:
            #     skip = 1
            camera = cgroup.cameras[i_vid]
            rows, size = detect_video_pts(cropped_vid, board, camera, is2sided=is2sided, skip=skip)

            cropped_vid_metadata = navigation_utilities.parse_cropped_calibration_video_name(cropped_vid)
            # undistort the points in the rows list
            # translate points back to full frame, then undistort and unnormalize
            for i_row, row in enumerate(rows):
                if np.shape(row['corners'])[0] != len(row['ids']):
                    continue
                orig_coord_x = row['corners'][:, :, 0] + cropped_vid_metadata['crop_params'][0]
                orig_coord_y = row['corners'][:, :, 1] + cropped_vid_metadata['crop_params'][2]
                orig_coord = np.hstack((orig_coord_x, orig_coord_y))

                # not sure what the difference is between 'filled' and 'corners' in each row dictionary, just trying to make
                # this work with anipose
                orig_filled_x = row['filled'][:, :, 0] + cropped_vid_metadata['crop_params'][0]
                orig_filled_y = row['filled'][:, :, 1] + cropped_vid_metadata['crop_params'][2]
                orig_filled = np.hstack((orig_filled_x, orig_filled_y))

                orig_ud_norm = cv2.undistortPoints(orig_coord, cam_intrinsics['mtx'], cam_intrinsics['dist'])
                # orig_ud_norm = cv2.undistortPoints(orig_filled, cam_intrinsics['mtx'], cam_intrinsics['dist'])
                corners_ud = cvb.unnormalize_points(orig_ud_norm, cam_intrinsics['mtx'])

                filled_ud_norm = cv2.undistortPoints(orig_filled, cam_intrinsics['mtx'], cam_intrinsics['dist'])
                filled_ud = cvb.unnormalize_points(filled_ud_norm, cam_intrinsics['mtx'])

                if isinstance(board, Checkerboard):
                    # make sure the top left corner is always labeled first in the direct view and the labels go left->right across rows
                    # make sure the top right corner is labeled first in the mirror views and labels go right->left across rows

                    fliplr = True
                    if 'dir' in cropped_vid:
                        fliplr = False

                    oc = corners_ud
                    corners_ud = reorder_checkerboard_points(corners_ud, board.get_size(), fliplr)
                    filled_ud = reorder_checkerboard_points(filled_ud, board.get_size(), fliplr)
                corners_ud = np.expand_dims(corners_ud, 1)
                filled_ud = np.expand_dims(filled_ud, 1)

                rows[i_row]['corners_distorted'] = copy.deepcopy(orig_coord)   # these are still in the full video reference frame, but still distorted
                rows[i_row]['corners'] = copy.deepcopy(corners_ud)
                rows[i_row]['filled'] = filled_ud

                # rows_cam.extend(rows)

            all_rows.append(rows)

    # put in a catch here if the number of points detected is too low
    # check_detections(board, all_rows, cropped_vids, full_calib_vid_name, cam_intrinsics)

    return all_rows


def overlay_rows(rows, orig_cal_vid, cam_intrinsics):

    cap = cv2.VideoCapture(orig_cal_vid)

    # for i_row, row in enumerate(rows):
    i_row = 0
    row = rows[i_row]

    cap.set(cv2.CAP_PROP_POS_FRAMES, row['framenum'])
    res, img = cap.read()

    fig = plt.figure()
    ax = fig.add_subplot()
    ax.imshow(img)

    ax.scatter(row['corners_distorted'][:,0], row['corners_distorted'][:,1])

    img_ud = cv2.undistort(img, cam_intrinsics['mtx'], cam_intrinsics['dist'])

    fig2 = plt.figure()
    ax2 = fig2.add_subplot()
    ax2.imshow(img_ud)

    ax2.scatter(row['corners'][:, 0, 0], row['corners'][:, 0, 1])

    cap.release()



    # mirror_calib_vid_name = navigation_utilities.calib_vid_name_from_cropped_calib_vid_name(cropped_vid)
    #
    # # load original video, undistort a frame, and overlay detected points
    # full_calib_vid_name = navigation_utilities.find_mirror_calibration_video(mirror_calib_vid_name,
    #                                                                          parent_directories)
    # frame_num = 318
    # # find this frame for each "camera"
    # row_idx = np.empty(3)
    # frame_pts = []
    # for cam_rows in all_rows:
    #     # find this frame number for this camera
    #     frame_list = [row['framenum'] for row in cam_rows]
    #     try:
    #         row_idx = frame_list.index(frame_num)
    #         frame_pts.append(np.squeeze(cam_rows[row_idx]['corners']))
    #     except:
    #         pass
    #
    # test_point_id(full_calib_vid_name, frame_num, frame_pts, cam_intrinsics)
    #
    #         # if 'mirror' in cropped_vid and i_row==10:
    #         #     cap = cv2.VideoCapture(cropped_vid)
    #         #     cap.set(cv2.CAP_PROP_POS_FRAMES, row['framenum'])
    #         #     res, img = cap.read()
    #         #
    #         #     cap.release()
    #         #
    #         #     plt.figure()
    #         #     plt.imshow(img)
    #         #     for ii, id in enumerate(row['ids']):
    #         #         plt.text(rows[i_row]['corners_distorted'][ii, 0, 0], rows[i_row]['corners_distorted'][ii, 0, 1], '{:d}'.format(id), c='r')
    #         #     # plt.scatter(row['corners'][:,:,0], row['corners'][:,:,1])
    #         #     # plt.scatter(corners_ud[:,:,0], corners_ud[:,:,1])
    #         #     # plt.show()
    #         #
    #         #     plt.figure()
    #         #     img_flip = cv2.flip(img, 1)
    #         #     plt.imshow(img_flip)
    #         #     for ii, id in enumerate(row['ids']):
    #         #         plt.text(rows[i_row]['corners'][ii, 0, 0], rows[i_row]['corners'][ii, 0, 1], '{:d}'.format(id), c='r')
    #         #
    #         #
    #         #     plt.show()
    #         #     pass
    #
    # return all_rows


def test_point_id(vid_name, frame_num, pts, cam_intrinsics):
    cap = cv2.VideoCapture(vid_name)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)

    res, img = cap.read()

    cap.release()

    img_ud = cv2.undistort(img, cam_intrinsics['mtx'], cam_intrinsics['dist'])

    plt.imshow(img_ud)

    if np.shape(pts[0]) != np.shape(pts[1]):
        # the same number of points wasn't found in each view
        for view_pts in pts:
            for i_pt in range(np.shape(view_pts)[0]):
                plt.text(view_pts[i_pt,0], view_pts[i_pt, 1], '{:d}'.format(i_pt), c='b')
    else:
        pts = np.squeeze(pts)
        if pts.ndim == 3:
            for pts_array in pts:
                for i_pt, pt in enumerate(pts_array):
                    plt.text(pt[0], pt[1], '{:d}'.format(i_pt), c='r')
                plt.scatter(pts_array[:, 0], pts_array[:, 1])
        else:
            for i_pt, pt in enumerate(pts):
                plt.text(pt[0], pt[1], '{:d}'.format(i_pt), c='r')
            plt.scatter(pts[:, 0], pts[:, 1])

    plt.show()

    pass


def get_rows_cropped_vids_anipose(cropped_vids, cam_intrinsics, board, parent_directories):
    # all_rows = []
    #
    # for cix, (cam, cam_videos) in enumerate(zip(self.cameras, videos)):
    #     rows_cam = []
    #     for vnum, vidname in enumerate(cam_videos):
    #         if verbose: print(vidname)
    #         rows = board.detect_video(vidname, prefix=vnum, progress=verbose)
    #         if verbose: print("{} boards detected".format(len(rows)))
    #         rows_cam.extend(rows)
    #     all_rows.append(rows_cam)
    #
    # return all_rows

    # currently a legacy version where mirror views are cropped out and flipped left-right with the idea that anipose
    # will consider each view as a virtual camera. That didn't work very well, though.

    all_rows = []
    for cropped_vid in cropped_vids:
        rows_cam = []
        rows, size = detect_video_pts(cropped_vid, board)

        cropped_vid_metadata = navigation_utilities.parse_cropped_calibration_video_name(cropped_vid)
        #tooo: undistort the points in the rows list, and flip them left-right if from a mirror view

        # translate points back to full frame, then undistort, unnormalize, translate back into cropped frame, and fliplr if in a mirror view
        for i_row, row in enumerate(rows):
            orig_coord_x = row['corners'][:,:,0] + cropped_vid_metadata['crop_params'][0]
            orig_coord_y = row['corners'][:,:,1] + cropped_vid_metadata['crop_params'][2]
            orig_coord = np.hstack((orig_coord_x, orig_coord_y))

            orig_ud_norm = cv2.undistortPoints(orig_coord, cam_intrinsics['mtx'], cam_intrinsics['dist'])
            orig_ud = cvb.unnormalize_points(orig_ud_norm, cam_intrinsics['mtx'])

            corners_ud_x = orig_ud[:,0] - cropped_vid_metadata['crop_params'][0]
            corners_ud_y = orig_ud[:,1] - cropped_vid_metadata['crop_params'][2]

            fliplr = False
            if 'mirr' in cropped_vid:
                # need to flip the undistorted points left-right for proper camera group calibration
                # w = width of the cropped image
                w = cropped_vid_metadata['crop_params'][1] - cropped_vid_metadata['crop_params'][0] + 1
                corners_ud_x = w - corners_ud_x
                fliplr = True

            corners_ud = np.array([[c_x, x_y] for c_x, x_y in zip(corners_ud_x, corners_ud_y)])
            if isinstance(board, Checkerboard):
                # make sure the top left corner is always labeled first and the labels go across rows
                corners_ud = reorder_checkerboard_points(corners_ud, board.get_size(), fliplr)
            corners_ud = np.expand_dims(corners_ud, 1)

            rows[i_row]['corners_distorted'] = row['corners']
            rows[i_row]['corners'] = corners_ud

            rows_cam.extend(rows)

        all_rows.append(rows_cam)

            # if 'mirror' in cropped_vid and i_row==10:
            #     cap = cv2.VideoCapture(cropped_vid)
            #     cap.set(cv2.CAP_PROP_POS_FRAMES, row['framenum'])
            #     res, img = cap.read()
            #
            #     cap.release()
            #
            #     plt.figure()
            #     plt.imshow(img)
            #     for ii, id in enumerate(row['ids']):
            #         plt.text(rows[i_row]['corners_distorted'][ii, 0, 0], rows[i_row]['corners_distorted'][ii, 0, 1], '{:d}'.format(id), c='r')
            #     # plt.scatter(row['corners'][:,:,0], row['corners'][:,:,1])
            #     # plt.scatter(corners_ud[:,:,0], corners_ud[:,:,1])
            #     # plt.show()
            #
            #     plt.figure()
            #     img_flip = cv2.flip(img, 1)
            #     plt.imshow(img_flip)
            #     for ii, id in enumerate(row['ids']):
            #         plt.text(rows[i_row]['corners'][ii, 0, 0], rows[i_row]['corners'][ii, 0, 1], '{:d}'.format(id), c='r')
            #
            #
            #     plt.show()
            #     pass

    return all_rows

            # do the ID's need to be rearranged? Is that different for charuco vs checkerboard calibration?


            # comment in lines below to display on full original image
            # load original video frame
            # if 'direct' in cropped_vid:
            #     orig_video = navigation_utilities.find_calibration_video(cropped_vid_metadata, parent_directories['calibration_vids_parent'])
            #     cap = cv2.VideoCapture(orig_video)
            #
            #     cap.set(cv2.CAP_PROP_POS_FRAMES, row['framenum'])
            #     res, img = cap.read()
            #
            #     plt.imshow(img)
            #     for ii, id in enumerate(row['ids']):
            # #         plt.text(orig_coord[ii,0], orig_coord[ii,1], '{:d}'.format(id), c='r')
            #         plt.text(reordered_orig_pts[ii,0], reordered_orig_pts[ii,1], '{:d}'.format(id), c='r')
            #     # plt.scatter(orig_coord[:,0], orig_coord[:,1])
            #     # plt.scatter(orig_ud[:,0], orig_ud[:,1])
            #
            #     cap.release()
            #     plt.show()
            #     pass
            # if 'mirror' in cropped_vid:
            #     orig_video = navigation_utilities.find_calibration_video(cropped_vid_metadata, parent_directories['calibration_vids_parent'])
            #     cap = cv2.VideoCapture(orig_video)
            #
            #     cap.set(cv2.CAP_PROP_POS_FRAMES, row['framenum'])
            #     res, img = cap.read()
            #
            #     plt.imshow(img)
            #     for ii, id in enumerate(row['ids']):
            #         # plt.text(orig_coord[ii,0], orig_coord[ii,1], '{:d}'.format(id), c='r')
            #         plt.text(reordered_orig_pts[ii, 0], reordered_orig_pts[ii, 1], '{:d}'.format(id), c='r')
            #     # plt.scatter(orig_coord[:,0], orig_coord[:,1])
            #     # plt.scatter(orig_ud[:,0], orig_ud[:,1])
            #
            #     cap.release()
            #     plt.show()
            #     pass
            # if 'mirror' in cropped_vid:
            #     cap = cv2.VideoCapture(cropped_vid)
            #     cap.set(cv2.CAP_PROP_POS_FRAMES, row['framenum'])
            #     res, img = cap.read()
            #
            #     plt.imshow(img)
            #     plt.scatter(row['corners'][:,:,0], row['corners'][:,:,1])
            #     plt.scatter(corners_ud[:,:,0], corners_ud[:,:,1])
            #
            #     cap.release()
            #     pass




    # all_rows = []
    #
    # for cix, (cam, cam_videos) in enumerate(zip(self.cameras, videos)):
    #     rows_cam = []
    #     for vnum, vidname in enumerate(cam_videos):
    #         if verbose: print(vidname)
    #         rows = board.detect_video(vidname, prefix=vnum, progress=verbose)
    #         if verbose: print("{} boards detected".format(len(rows)))
    #         rows_cam.extend(rows)
    #     all_rows.append(rows_cam)
    #
    # return all_rows


def point_to_line_distance(line_pts, test_pt):
    '''

    :param line_pts: 2 x 2 or 2 x 3 matrix where each row is a point that defines the line
    :param test_pt: the point to which we are trying to find the distance
    :return:
    '''

    if np.shape(line_pts)[1] == 2:
        d = calc2Ddistance(line_pts[0, :], line_pts[1, :], test_pt)
    elif np.shape(line_pts)[1] == 3:
        d = calc3Ddistance(line_pts[0, :], line_pts[1, :], test_pt)

    return d


def calc2Ddistance(Q1, Q2, test_pt):
    d = abs(np.linalg.det(np.vstack((Q2 - Q1, test_pt - Q1)))) / np.linalg.norm(Q2 - Q1)

    return d


def calc3Ddistance(Q1, Q2, test_pt):

    # hasn't been tested
    d = np.linalg.norm(np.cross(Q2 - Q1, test_pt - Q1)) / np.linalg.norm(Q2 - Q1)

    return d


def deterimine_cboard_size(corners):

    deskewed_corners = deskew_cboard(corners)

    # now find the number of rows and columns in deskewed_corners, which should be in a more or less rectangular grid
    n_cols, n_rows = board_size_from_deskewed_corners(deskewed_corners)

    return n_cols, n_rows    # order is consistent with the way the checkerboard class returns the size


def board_size_from_deskewed_corners(deskewed_corners):
    # find gaps in x and y directions
    sorted_x = np.sort(deskewed_corners[:,0])
    sorted_y = np.sort(deskewed_corners[:,1])

    x_diff = np.diff(sorted_x)
    y_diff = np.diff(sorted_y)

    x_thresh = np.mean((max(x_diff), min(x_diff)))
    y_thresh = np.mean((max(y_diff), min(y_diff)))

    x_break_points = np.where(x_diff > x_thresh)[0]
    y_break_points = np.where(y_diff > y_thresh)[0]

    n_cols = len(x_break_points) + 1
    n_rows = len(y_break_points) + 1

    return n_cols, n_rows


def deskew_cboard(corners):

    # centroid_subtraction
    corners = np.squeeze(corners)
    mean_subtracted_corners = corners - np.mean(corners, axis=0)

    # first, find convex hull points and the 4 points that mark the corners of the full set
    cb_hull = cv2.convexHull(mean_subtracted_corners.astype(int))
    cb_hull = np.squeeze(cb_hull)
    top_left_cb_hull, top_left_idx = find_top_left_corner(cb_hull)
    bottom_right_cb_hull, bottom_right_idx = find_bottom_right_corner(cb_hull)

    # the top right corner would be the top left corner if the point are flipped left-right
    horizontally_inverted_corners = np.vstack((np.mean(mean_subtracted_corners[:, 0]) - mean_subtracted_corners[:, 0], mean_subtracted_corners[:, 1])).T

    top_left_h_inverted, top_left_h_inverted_idx = find_top_left_corner(horizontally_inverted_corners)
    top_right_cb_hull = mean_subtracted_corners[top_left_h_inverted_idx, :]

    # the bottom left corner of the original points would be top left if vertically flipped
    vertically_inverted_corners = np.vstack((mean_subtracted_corners[:, 0], np.mean(mean_subtracted_corners[:, 1]) - mean_subtracted_corners[:, 1])).T
    top_left_v_inverted, top_left_v_inverted_idx = find_top_left_corner(vertically_inverted_corners)
    bottom_left_cb_hull = mean_subtracted_corners[top_left_v_inverted_idx, :]

    source_points = np.array([top_left_cb_hull, top_right_cb_hull, bottom_right_cb_hull, bottom_left_cb_hull])

    # Calculate width and height from the source points
    width_A = np.sqrt(
        ((source_points[0][0] - source_points[1][0]) ** 2) + ((source_points[0][1] - source_points[1][1]) ** 2))
    width_B = np.sqrt(
        ((source_points[2][0] - source_points[3][0]) ** 2) + ((source_points[2][1] - source_points[3][1]) ** 2))
    max_width = max(int(width_A), int(width_B))

    height_A = np.sqrt(
        ((source_points[0][0] - source_points[3][0]) ** 2) + ((source_points[0][1] - source_points[3][1]) ** 2))
    height_B = np.sqrt(
        ((source_points[1][0] - source_points[2][0]) ** 2) + ((source_points[1][1] - source_points[2][1]) ** 2))
    max_height = max(int(height_A), int(height_B))

    # Define the destination points as a perfect rectangle
    destination_points = np.float32([
        [0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]
    ])

    # Get the perspective transform matrix
    matrix = cv2.getPerspectiveTransform(source_points.astype(np.float32), destination_points)

    deskewed_pts = np.squeeze(cv2.perspectiveTransform(mean_subtracted_corners.reshape(-1, 1, 2), matrix))

    # deskewed_pts = deskewed_pts + np.mean(corners, axis=0)

    return deskewed_pts


def find_row_breaks(sorted_y, n_rows):
    y_diff = np.diff(sorted_y)
    # indices of the n_rows-1 largest gaps, in ascending order of position
    break_idx = np.sort(np.argsort(y_diff)[-(n_rows - 1):]) if n_rows > 1 else np.array([], dtype=int)
    break_coord = (sorted_y[break_idx] + sorted_y[break_idx + 1]) / 2
    return break_coord


def match_deskewed_points(deskewed_dir_corners, deskewed_mirr_corners):

    n_dir_cols, n_dir_rows = board_size_from_deskewed_corners(deskewed_dir_corners)
    n_mirr_cols, n_mirr_rows = board_size_from_deskewed_corners(deskewed_mirr_corners)

    n_pts = np.shape(deskewed_dir_corners)[0]

    if (n_dir_cols != n_mirr_cols) or (n_dir_rows != n_mirr_rows):
        # the patterns don't match in the direct and mirror views
        # can add an exception here
        return None, None, None

    # find gaps in x and y directions
    sorted_dir_y = np.sort(deskewed_dir_corners[:,1])
    # dir_y_diff = np.diff(sorted_dir_y)
    # dir_y_thresh = np.mean((max(dir_y_diff), min(dir_y_diff)))
    # dir_y_break_idx = np.where(dir_y_diff > dir_y_thresh)[0]
    # dir_y_break_coord = (sorted_dir_y[dir_y_break_idx] + sorted_dir_y[dir_y_break_idx + 1]) / 2
    dir_y_break_coord = find_row_breaks(sorted_dir_y, n_dir_rows)

    sorted_mirr_y = np.sort(deskewed_mirr_corners[:,1])
    # mirr_y_diff = np.diff(sorted_mirr_y)
    # mirr_y_thresh = np.mean((max(mirr_y_diff), min(mirr_y_diff)))
    # mirr_y_break_idx = np.where(mirr_y_diff > mirr_y_thresh)[0]
    # mirr_y_break_coord = (sorted_mirr_y[mirr_y_break_idx] + sorted_mirr_y[mirr_y_break_idx + 1]) / 2
    mirr_y_break_coord = find_row_breaks(sorted_mirr_y, n_dir_rows)

    row_start_pt_idx = 0
    dir_pts_idx = np.zeros(n_pts, dtype=int)
    mirr_pts_idx = np.zeros(n_pts, dtype=int)

    for i_row in range(n_dir_rows):
        if i_row == 0:
            dir_row_bool = deskewed_dir_corners[:, 1] < dir_y_break_coord[i_row]
            mirr_row_bool = deskewed_mirr_corners[:, 1] < mirr_y_break_coord[i_row]
        elif i_row < n_dir_rows - 1:
            dir_row_bool = np.logical_and(deskewed_dir_corners[:, 1] < dir_y_break_coord[i_row],
                                          deskewed_dir_corners[:, 1] > dir_y_break_coord[i_row - 1])
            mirr_row_bool = np.logical_and(deskewed_mirr_corners[:, 1] < mirr_y_break_coord[i_row],
                                           deskewed_mirr_corners[:, 1] > mirr_y_break_coord[i_row - 1])
        else:
            dir_row_bool = deskewed_dir_corners[:, 1] > dir_y_break_coord[i_row - 1]
            mirr_row_bool = deskewed_mirr_corners[:, 1] > mirr_y_break_coord[i_row - 1]

        dir_row_idx = np.nonzero(dir_row_bool)[0]
        mirr_row_idx = np.nonzero(mirr_row_bool)[0]

        if len(dir_row_idx) != len(mirr_row_idx):
            # rows don't match up between direct and mirror view; bail or handle explicitly
            return None, None, None

        n_row_pts = len(dir_row_idx)
        dir_row_pts = deskewed_dir_corners[dir_row_idx, :]
        mirr_row_pts = deskewed_mirr_corners[mirr_row_idx, :]

        sorted_dir_idx = np.argsort(dir_row_pts[:, 0])
        sorted_mirr_idx = np.flip(np.argsort(mirr_row_pts[:, 0]))

        dir_pts_idx[row_start_pt_idx:row_start_pt_idx + n_row_pts] = dir_row_idx[sorted_dir_idx]
        mirr_pts_idx[row_start_pt_idx:row_start_pt_idx + n_row_pts] = mirr_row_idx[sorted_mirr_idx]
        row_start_pt_idx += n_row_pts

    # row_start_pt_idx = 0
    # dir_pts_idx = np.zeros(n_pts)
    # mirr_pts_idx = np.zeros(n_pts)
    # for i_row in range(n_dir_rows):
    #
    #     if i_row == 0:
    #         dir_row_bool = deskewed_dir_corners[:, 1] < dir_y_break_coord[i_row]
    #         mirr_row_bool = deskewed_mirr_corners[:, 1] < mirr_y_break_coord[i_row]
    #     elif i_row < n_dir_rows - 1:
    #         dir_row_bool = np.logical_and(deskewed_dir_corners[:, 1] < dir_y_break_coord[i_row], deskewed_dir_corners[:, 1] > dir_y_break_coord[i_row-1])
    #         mirr_row_bool = np.logical_and(deskewed_mirr_corners[:, 1] < mirr_y_break_coord[i_row],
    #                                       deskewed_mirr_corners[:, 1] > mirr_y_break_coord[i_row - 1])
    #     else:
    #         dir_row_bool = deskewed_dir_corners[:, 1] > dir_y_break_coord[i_row-1]
    #         mirr_row_bool = deskewed_mirr_corners[:, 1] > mirr_y_break_coord[i_row-1]
    #
    #     dir_row_idx = np.nonzero(dir_row_bool)[0]
    #     mirr_row_idx = np.nonzero(mirr_row_bool)[0]
    #     dir_row_pts = deskewed_dir_corners[dir_row_bool, :]
    #     mirr_row_pts = deskewed_mirr_corners[mirr_row_bool, :]
    #
    #     sorted_dir_idx = np.argsort(dir_row_pts[:, 0])
    #     sorted_mirr_idx = np.argsort(mirr_row_pts[:, 0])
    #     sorted_mirr_idx = np.flip(sorted_mirr_idx)
    #
    #     dir_pts_idx[row_start_pt_idx:row_start_pt_idx + n_dir_cols] = dir_row_idx[sorted_dir_idx]
    #     mirr_pts_idx[row_start_pt_idx:row_start_pt_idx + n_mirr_cols] = mirr_row_idx[sorted_mirr_idx]
    #     row_start_pt_idx += n_dir_cols

    dir_ids = np.array(range(n_pts))   # point ids should start at 0 then increase left to right in the direct view and wrap to the next column
    dir_pts_idx = dir_pts_idx.astype(int)
    mirr_pts_idx = mirr_pts_idx.astype(int)

    return dir_pts_idx, mirr_pts_idx, dir_ids


def match_deskewed_csv_points(deskewed_dir_corners, deskewed_mirr_corners):

    n_dir_cols, n_dir_rows = board_size_from_deskewed_corners(deskewed_dir_corners)
    n_mirr_cols, n_mirr_rows = board_size_from_deskewed_corners(deskewed_mirr_corners)

    n_pts = np.shape(deskewed_dir_corners)[0]

    if (n_dir_cols != n_mirr_cols) or (n_dir_rows != n_mirr_rows):
        # the patterns don't match in the direct and mirror views
        # can add an exception here
        return None, None, None

    # find gaps in x and y directions
    sorted_dir_y = np.sort(deskewed_dir_corners[:,1])
    # dir_y_diff = np.diff(sorted_dir_y)
    # dir_y_thresh = np.mean((max(dir_y_diff), min(dir_y_diff)))
    # dir_y_break_idx = np.where(dir_y_diff > dir_y_thresh)[0]
    # dir_y_break_coord = (sorted_dir_y[dir_y_break_idx] + sorted_dir_y[dir_y_break_idx + 1]) / 2
    dir_y_break_coord = find_row_breaks(sorted_dir_y, n_dir_rows)

    sorted_mirr_y = np.sort(deskewed_mirr_corners[:,1])
    # mirr_y_diff = np.diff(sorted_mirr_y)
    # mirr_y_thresh = np.mean((max(mirr_y_diff), min(mirr_y_diff)))
    # mirr_y_break_idx = np.where(mirr_y_diff > mirr_y_thresh)[0]
    # mirr_y_break_coord = (sorted_mirr_y[mirr_y_break_idx] + sorted_mirr_y[mirr_y_break_idx + 1]) / 2
    mirr_y_break_coord = find_row_breaks(sorted_mirr_y, n_dir_rows)

    row_start_pt_idx = 0
    dir_pts_idx = np.zeros(n_pts, dtype=int)
    mirr_pts_idx = np.zeros(n_pts, dtype=int)

    for i_row in range(n_dir_rows):
        if i_row == 0:
            dir_row_bool = deskewed_dir_corners[:, 1] < dir_y_break_coord[i_row]
            mirr_row_bool = deskewed_mirr_corners[:, 1] < mirr_y_break_coord[i_row]
        elif i_row < n_dir_rows - 1:
            dir_row_bool = np.logical_and(deskewed_dir_corners[:, 1] < dir_y_break_coord[i_row],
                                          deskewed_dir_corners[:, 1] > dir_y_break_coord[i_row - 1])
            mirr_row_bool = np.logical_and(deskewed_mirr_corners[:, 1] < mirr_y_break_coord[i_row],
                                           deskewed_mirr_corners[:, 1] > mirr_y_break_coord[i_row - 1])
        else:
            dir_row_bool = deskewed_dir_corners[:, 1] > dir_y_break_coord[i_row - 1]
            mirr_row_bool = deskewed_mirr_corners[:, 1] > mirr_y_break_coord[i_row - 1]

        dir_row_idx = np.nonzero(dir_row_bool)[0]
        mirr_row_idx = np.nonzero(mirr_row_bool)[0]

        if len(dir_row_idx) != len(mirr_row_idx):
            # rows don't match up between direct and mirror view; bail or handle explicitly
            return None, None, None

        n_row_pts = len(dir_row_idx)
        dir_row_pts = deskewed_dir_corners[dir_row_idx, :]
        mirr_row_pts = deskewed_mirr_corners[mirr_row_idx, :]

        sorted_dir_idx = np.argsort(dir_row_pts[:, 0])
        sorted_mirr_idx = np.flip(np.argsort(mirr_row_pts[:, 0]))

        dir_pts_idx[row_start_pt_idx:row_start_pt_idx + n_row_pts] = dir_row_idx[sorted_dir_idx]
        mirr_pts_idx[row_start_pt_idx:row_start_pt_idx + n_row_pts] = mirr_row_idx[sorted_mirr_idx]
        row_start_pt_idx += n_row_pts

    # row_start_pt_idx = 0
    # dir_pts_idx = np.zeros(n_pts)
    # mirr_pts_idx = np.zeros(n_pts)
    # for i_row in range(n_dir_rows):
    #
    #     if i_row == 0:
    #         dir_row_bool = deskewed_dir_corners[:, 1] < dir_y_break_coord[i_row]
    #         mirr_row_bool = deskewed_mirr_corners[:, 1] < mirr_y_break_coord[i_row]
    #     elif i_row < n_dir_rows - 1:
    #         dir_row_bool = np.logical_and(deskewed_dir_corners[:, 1] < dir_y_break_coord[i_row], deskewed_dir_corners[:, 1] > dir_y_break_coord[i_row-1])
    #         mirr_row_bool = np.logical_and(deskewed_mirr_corners[:, 1] < mirr_y_break_coord[i_row],
    #                                       deskewed_mirr_corners[:, 1] > mirr_y_break_coord[i_row - 1])
    #     else:
    #         dir_row_bool = deskewed_dir_corners[:, 1] > dir_y_break_coord[i_row-1]
    #         mirr_row_bool = deskewed_mirr_corners[:, 1] > mirr_y_break_coord[i_row-1]
    #
    #     dir_row_idx = np.nonzero(dir_row_bool)[0]
    #     mirr_row_idx = np.nonzero(mirr_row_bool)[0]
    #     dir_row_pts = deskewed_dir_corners[dir_row_bool, :]
    #     mirr_row_pts = deskewed_mirr_corners[mirr_row_bool, :]
    #
    #     sorted_dir_idx = np.argsort(dir_row_pts[:, 0])
    #     sorted_mirr_idx = np.argsort(mirr_row_pts[:, 0])
    #     sorted_mirr_idx = np.flip(sorted_mirr_idx)
    #
    #     dir_pts_idx[row_start_pt_idx:row_start_pt_idx + n_dir_cols] = dir_row_idx[sorted_dir_idx]
    #     mirr_pts_idx[row_start_pt_idx:row_start_pt_idx + n_mirr_cols] = mirr_row_idx[sorted_mirr_idx]
    #     row_start_pt_idx += n_dir_cols

    dir_ids = np.array(range(n_pts))   # point ids should start at 0 then increase left to right in the direct view and wrap to the next column
    dir_pts_idx = dir_pts_idx.astype(int)
    mirr_pts_idx = mirr_pts_idx.astype(int)

    return dir_pts_idx, mirr_pts_idx, dir_ids


def match_mirror_points_3views(dir_corners,mirr_corners, board, dir_max_dist_from_line=5, mirr_max_dist_from_line=3):

    remaining_dir_corners = np.copy(dir_corners)
    remaining_mirr_corners = np.copy(mirr_corners)
    n_points = np.shape(dir_corners)[0]
    n_matches = 0

    match_idx = np.zeros((n_points, 2), dtype=int)


    while np.shape(remaining_dir_corners)[0] > 0:

        if np.shape(remaining_dir_corners)[0] == 1:
            # only one point left
            dir_mindist_row = np.where((dir_corners == remaining_dir_corners).all(axis=1))
            if type(dir_mindist_row) is tuple:
                dir_mindist_row = dir_mindist_row[0]
            try:
                mir_mindist_row = np.where((mirr_corners == remaining_mirr_corners).all(axis=1))
            except:
                pass
            if type(mir_mindist_row) is tuple:
                mir_mindist_row = mir_mindist_row[0]

            try:
                match_idx[n_matches, 0] = dir_mindist_row
                match_idx[n_matches, 1] = mir_mindist_row
            except:
                pass

            remaining_dir_corners = np.array([])
            remaining_mirr_corners = np.array([])

        else:
            supporting_lines = find_supporting_lines(remaining_dir_corners, remaining_mirr_corners)

            for i_line in range(2):
                test_pt1 = np.squeeze(supporting_lines[i_line, 0, :])
                test_pt2 = np.squeeze(supporting_lines[i_line, 1, :])

                # is test_pt1 in the direct or mirror view?
                test_is_dir_pt = np.any(np.all(dir_corners == test_pt1, axis=1))
                if test_is_dir_pt:
                    # test_pt1 is in the direct view, test_pt2 is in the mirror view
                    dir_mindist_row = np.where(np.all(dir_corners == test_pt1, axis=1))[0][0]
                    mir_mindist_row = np.where(np.all(mirr_corners == test_pt2, axis=1))[0][0]

                    remaining_dir_row = np.where(np.all(remaining_dir_corners == test_pt1, axis=1))[0][0]
                    remaining_mirr_row = np.where(np.all(remaining_mirr_corners == test_pt2, axis=1))[0][0]
                else:
                    # test_pt2 is in the direct view, test_pt1 is in the mirror view
                    try:
                        mir_mindist_row = np.where(np.all(mirr_corners == test_pt1, axis=1))[0][0]
                    except:
                        pass
                    try:
                        dir_mindist_row = np.where(np.all(dir_corners == test_pt2, axis=1))[0][0]
                    except:
                        pass
                    try:
                        remaining_dir_row = np.where(np.all(remaining_dir_corners == test_pt2, axis=1))[0][0]
                    except:
                        pass
                    try:
                        remaining_mirr_row = np.where(np.all(remaining_mirr_corners == test_pt1, axis=1))[0][0]
                    except:
                        pass


                # have potential matches - is it possible that there is a better match that lies along the same line (hidden
                # by noise in how accurately points were marked/identifed)?
                n_remaining_points = np.shape(remaining_dir_corners)[0]
                mirr_dist_from_line = np.empty(n_remaining_points)
                dir_dist_from_line = np.empty(n_remaining_points)
                mirr_dist_from_line[:] = np.nan
                dir_dist_from_line[:] = np.nan
                supporting_line = np.squeeze(supporting_lines[i_line, :, :])
                for i_corner in range(n_remaining_points):
                    try:
                        mirr_dist_from_line[i_corner] = point_to_line_distance(supporting_line, remaining_mirr_corners[i_corner, :])
                    except:
                        pass
                    dir_dist_from_line[i_corner] = point_to_line_distance(supporting_line,
                                                                           remaining_dir_corners[i_corner, :])

                mirr_candidates = np.where(mirr_dist_from_line < mirr_max_dist_from_line)[0]
                dir_candidates = np.where(dir_dist_from_line < dir_max_dist_from_line)[0]

                if len(mirr_candidates) == 1 and len(dir_candidates) == 1:
                    # only one candidate point in each view
                    match_idx[n_matches, 0] = dir_mindist_row
                    match_idx[n_matches, 1] = mir_mindist_row
                    n_matches += 1

                    remaining_dir_corners = np.delete(remaining_dir_corners, remaining_dir_row, axis=0)
                    remaining_mirr_corners = np.delete(remaining_mirr_corners, remaining_mirr_row, axis=0)

                    continue

                # if len(mirr_candidates) != len(dir_candidates):
                #     # multiple candidates in at least one view
                #     try:
                #         match_idx[n_matches, 0] = dir_mindist_row
                #         match_idx[n_matches, 1] = mir_mindist_row
                #         n_matches += 1
                #     except:
                #         pass
                #
                #     # remove the rows that were just matched
                #     remaining_dir_corners = np.delete(remaining_dir_corners, remaining_dir_row, axis=0)
                #     try:
                #         remaining_mirr_corners = np.delete(remaining_mirr_corners, remaining_mirr_row, axis=0)
                #     except:
                #         pass
                #     continue

                # multiple candidate matches along the supporting line
                mirr_dir_distance = np.zeros((len(dir_candidates), len(mirr_candidates)))
                for i_dirpt in range(len(dir_candidates)):
                    for i_mirrpt in range(len(mirr_candidates)):
                        mirr_dir_distance[i_dirpt, i_mirrpt] = np.linalg.norm(remaining_dir_corners[dir_candidates[i_dirpt], :] -
                                                                              remaining_mirr_corners[mirr_candidates[i_mirrpt], :])

                # which direct/mirror points are closest to each other? (they're a match due to mirror symmetry)
                try:
                    m_mindist, n_mindist = (mirr_dir_distance == np.min(mirr_dir_distance)).nonzero()  # m is the row, n the column where the minimum is
                except:
                    pass

                # m_maxdist, n_maxdist = (mirr_dir_distance == np.max(mirr_dir_distance)).nonzero()  # m is the row, n the column where the maximum is
                try:
                    mindist_dirpt = remaining_dir_corners[dir_candidates[m_mindist], :]
                except:
                    pass
                mindist_mirrpt = remaining_mirr_corners[mirr_candidates[n_mindist], :]

                # maxdist_dirpt = remaining_dir_corners[dir_candidates[m_maxdist], :]
                # maxdist_mirrpt = remaining_mirr_corners[mirr_candidates[n_maxdist], :]

                try:
                    mir_mindist_row = np.where(np.all(mirr_corners == mindist_mirrpt, axis=1))[0][0]
                except:
                    pass
                dir_mindist_row = np.where(np.all(dir_corners == mindist_dirpt, axis=1))[0][0]

                # mir_maxdist_row = np.where(np.all(mirr_corners == maxdist_mirrpt, axis=1))[0][0]
                # dir_maxdist_row = np.where(np.all(dir_corners == maxdist_dirpt, axis=1))[0][0]

                match_idx[n_matches, 0] = dir_mindist_row
                match_idx[n_matches, 1] = mir_mindist_row
                n_matches += 1
                # match_idx[n_matches, 0] = mir_maxdist_row
                # match_idx[n_matches, 1] = dir_maxdist_row
                # n_matches += 1

                try:
                    remaining_dir_row = np.where(np.all(remaining_dir_corners == mindist_dirpt, axis=1))[0][0]
                except:
                    pass
                remaining_mirr_row = np.where(np.all(remaining_mirr_corners == mindist_mirrpt, axis=1))[0][0]

                # remove the rows that were just matched
                remaining_dir_corners = np.delete(remaining_dir_corners, remaining_dir_row, axis=0)
                remaining_mirr_corners = np.delete(remaining_mirr_corners, remaining_mirr_row, axis=0)

                # make sure that supporting lines include only points that remain (sometimes the preceding lines remove
                # an end point from supporting lines, so an error gets thrown on the next loop interation)
                supporting_lines = find_supporting_lines(remaining_dir_corners, remaining_mirr_corners)

    # dir_corners, mirr_corners, dir_ids, mirr_ids = match_mirror_points(mirr_corners, dir_corners)
    matched_dir_corners = dir_corners[match_idx[:, 0], :]
    matched_mirr_corners = mirr_corners[match_idx[:, 1], :]

    if board is not None:
        dir_ids = find_pt_ids(matched_dir_corners, board)
        # since the direct and mirror points should be matched, the points order will be the same for both
    else:
        dir_ids = None

    return matched_dir_corners, matched_mirr_corners, dir_ids


def match_mirror_points(dir_corners, mirr_corners, board, dir_max_dist_from_line=5, mirr_max_dist_from_line=3):

    deskewed_dir_corners = deskew_cboard(dir_corners)
    deskewed_mirr_corners = deskew_cboard(mirr_corners)

    dir_corners_idx, mirr_corners_idx, dir_ids = match_deskewed_points(deskewed_dir_corners, deskewed_mirr_corners)

    matched_dir_corners = dir_corners[dir_corners_idx, :]
    matched_mirr_corners = mirr_corners[mirr_corners_idx, :]

    return matched_dir_corners, matched_mirr_corners, dir_ids


def match_mirror_csv_points(all_corners, n_views=3):

    pts_per_view = (np.shape(all_corners)[0] / n_views)
    if pts_per_view != int(pts_per_view):
        print('mismatched numbers of points for direct and mirror views')
        return None, None, None
    pts_per_view = int(pts_per_view)
    x_sorted_idx = np.argsort(all_corners[:, 0])
    left_mirr_corners = all_corners[x_sorted_idx[:pts_per_view], :]
    right_mirr_corners = all_corners[x_sorted_idx[-pts_per_view:], :]
    dir_corners = all_corners[x_sorted_idx[pts_per_view:2*pts_per_view], :]
    deskewed_dir_corners = deskew_cboard(dir_corners)
    deskewed_lmirr_corners = deskew_cboard(left_mirr_corners)
    deskewed_rmirr_corners = deskew_cboard(right_mirr_corners)

    dir_corners_idx_left, lmirr_corners_idx, dir_ids_left = match_deskewed_csv_points(deskewed_dir_corners, deskewed_lmirr_corners)
    dir_corners_idx_right, rmirr_corners_idx, dir_ids_right = match_deskewed_csv_points(deskewed_dir_corners,
                                                                            deskewed_rmirr_corners)
    matched_dir_corners = dir_corners[dir_corners_idx_left, :]
    matched_lmirr_corners = left_mirr_corners[lmirr_corners_idx, :]
    matched_rmirr_corners = np.zeros((pts_per_view, 2))
    for i_pt in range(pts_per_view):
        # find the index of this direct corner in dir_corners_idx_right
        right_corner_idx = np.where(dir_corners_idx_right == dir_corners_idx_left[i_pt])[0]
        matched_rmirr_corners[i_pt, :] = right_mirr_corners[rmirr_corners_idx[right_corner_idx], :]

    return matched_dir_corners, matched_lmirr_corners, matched_rmirr_corners


def find_top_left_corner(corners):
    # have to manipulate x-values because sometimes vertical overwhelms the horizontal if the chessboard in angled too
    # much away from the camera
    stretched_corners = np.copy(corners)
    stretched_corners[:, 0] = (corners[:, 0] - np.min(corners[:, 0])) * 1
    top_left_stretched_pt = stretched_corners[0, :]
    top_left_idx = 0
    for i_corner, corner in enumerate(stretched_corners):
        if np.sum(corner) < np.sum(top_left_stretched_pt):
            top_left_stretched_pt = corner
            top_left_idx = i_corner

    top_left_pt = corners[top_left_idx, :]

    return top_left_pt, top_left_idx


def find_bottom_right_corner(corners):
    botom_right_pt = corners[0, :]
    bottom_right_idx = 0
    for i_corner, corner in enumerate(corners):
        if np.sum(corner) > np.sum(botom_right_pt):
            botom_right_pt = corner
            bottom_right_idx = i_corner

    return botom_right_pt, bottom_right_idx


def find_pt_ids(corners, board):
    board_size = deterimine_cboard_size(corners)

    # board_size = np.array(board.get_size()) - 1
    n_rows = board_size[1]
    n_cols = board_size[0]
    # I suppose the above could be wrong if the geometry changes, but I think this is safe for now, at least for the mirror calibration -DL 12/17/2024

    n_pts = np.shape(corners)[0]
    pt_ids = np.zeros(n_pts, dtype=int)

    remaining_corners = np.copy(corners)
    pt_id_idx = 0
    for i_row in range(n_rows):
        # find the top left corner
        if i_row < n_rows - 1:
            top_left, top_left_idx = find_top_left_corner(remaining_corners)
        else:
            # if we're on the last row, the algorithm for finding the top left might fail if the row is angled upwards too steeply
            # just take the left-most point
            top_left = remaining_corners[remaining_corners[:, 0] == min(remaining_corners[:, 0]), :]

        top_left = np.squeeze(top_left)
        cur_pt = top_left
        top_left_idx = np.where(np.all(corners == top_left, axis=1))[0][0]
        pt_ids[top_left_idx] = pt_id_idx
        pt_id_idx += 1
        cur_remaining_corner_idx = np.where(np.all(remaining_corners == cur_pt, axis=1))[0][0]
        remaining_corners = np.delete(remaining_corners, cur_remaining_corner_idx, axis=0)
        for i_col in range(1, n_cols):   # start with 1 because we already captured the first point in the row
            # the next point will be the closest point to the right. Maybe there's some weird geometry where that isn't true, but should be good enough
            pts_to_right = remaining_corners[remaining_corners[:, 0] > cur_pt[0], :]


            # calculate distance to each of the other points to the right of this one
            d_right = np.linalg.norm(pts_to_right - cur_pt, axis=1)
            try:
                cur_pt = np.squeeze(pts_to_right[d_right == np.min(d_right), :])
            except:
                pass
            cur_corner_idx = np.where(np.all(corners == cur_pt, axis=1))[0][0]

            pt_ids[cur_corner_idx] = pt_id_idx
            pt_id_idx += 1

            cur_remaining_corner_idx = np.where(np.all(remaining_corners == cur_pt, axis=1))[0][0]
            remaining_corners = np.delete(remaining_corners, cur_remaining_corner_idx, axis=0)

    return pt_ids

    # if top_left[1] == min(corners[:, 1]):
    #     # the top left corner is the highest point in the top row
    #     n_remaining_corners = n_pts
    #     cur_pt = top_left
    #     top_left_idx = np.where(np.all(corners == top_left, axis=1))[0][0]
    #     pt_ids[top_left_idx] = 0
    #     pt_id_idx = 1
    #     for i_row in range(board_size[1]):
    #         # the next board_size[0] - 1 points should be the two points
    #         if top_left[1] == min(remaining_corners[:, 1]):
    #             min_remaining_y_idx = remaining_corners[:, 1] == np.min(remaining_corners[:, 1])
    #             cur_pt = remaining_corners[min_remaining_y_idx, :]
    #
    #
    #     while n_remaining_corners > 1:
    #         # remove the point that already was allocated
    #         remaining_cur_pt_idx = np.where(np.all(remaining_corners == cur_pt, axis=1))[0][0]
    #         remaining_corners = np.delete(remaining_corners, remaining_cur_pt_idx, axis=0)
    #         n_remaining_corners -= 1
    #
    #         # for this tilt, each successively lower point should be the next point in the list
    #         min_remaining_y_idx = remaining_corners[:, 1] == np.min(remaining_corners[:, 1])
    #         cur_pt = remaining_corners[min_remaining_y_idx, :]
    #         try:
    #             cur_pt_idx = np.where(np.all(corners == cur_pt, axis=1))[0][0]
    #         except:
    #             pass
    #         pt_ids[cur_pt_idx] = pt_id_idx
    #         pt_id_idx += 1
    #
    # else:
    #     # I'm pretty sure this means rectangle is tilted up to the right
    #     # this means the other points in the top row will all be higher (lower y) than the top left point
    #     n_remaining_corners = n_pts
    #     cur_top_left = top_left
    #     pt_id_idx = 0
    #     while n_remaining_corners > 0:
    #         # assign the top left point index into the pt_ids vector
    #         top_left_idx = np.where(np.all(corners == cur_top_left, axis=1))[0][0]
    #         pt_ids[top_left_idx] = pt_id_idx
    #         pt_id_idx += 1
    #
    #         # remove the top left point from the remaining points
    #         cur_top_left_idx = np.where(np.all(remaining_corners == cur_top_left, axis=1))[0][0]
    #         remaining_corners = np.delete(remaining_corners, cur_top_left_idx, axis=0)
    #
    #         # find points among the ones that are left that are higher than the current leftmost point
    #         row_pts_bool = remaining_corners[:, 1] < cur_top_left[1]
    #         cur_row_pts = remaining_corners[row_pts_bool, :]
    #         cur_row_idx = np.where(row_pts_bool)[0]
    #
    #         # find the indices of these points in the original corners array
    #         corners_row_idxs = [np.where(np.all(corners == cur_row_pt, axis=1))[0][0] for cur_row_pt in cur_row_pts]
    #         cur_pt_order = np.argsort(corners[corners_row_idxs, 0])
    #
    #         for row_pt in cur_pt_order:
    #             pt_ids[corners_row_idxs[row_pt]] = pt_id_idx
    #             pt_id_idx += 1
    #
    #         # remove points we've already sorted into rows
    #         remaining_corners = np.delete(remaining_corners, cur_row_idx, axis=0)
    #         n_remaining_corners = np.shape(remaining_corners)[0]
    #         if n_remaining_corners > 0:
    #             cur_top_left, _ = find_top_left_corner(remaining_corners)

    ## for testing whether the order came out right
    fig = plt.figure()
    ax = fig.add_subplot()
    ax.scatter(corners[:, 0], corners[:, 1])
    for i_corner, corner in enumerate(corners):
        ax.text(corner[0], corner[1], '{:d}'.format(pt_ids[i_corner]))
    ax.invert_yaxis()

def detect_fullvideo_pts(calibration_vid, cam, cam_intrinsics, boards, session_row, prefix=None, skip=20, progress=True, min_rows_detected=20, mirrors=['lm', 'rm']):
    cap = cv2.VideoCapture(calibration_vid)

    _, cvid_name = os.path.split(calibration_vid)

    if not cap.isOpened():
        raise FileNotFoundError(f'missing video file "{calibration_vid}"')

    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = (w, h)

    if length < 10:
        length = int(1e9)
        progress = False
    rows = []

    go = int(skip / 2)

    if progress:
        it = trange(length, ncols=70)
    else:
        it = range(length)

    for framenum in it:
        ret, frame = cap.read()
        if not ret:
            break
        if framenum % skip != 0 and go <= 0:
            continue

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # crop the frame
        cam_crop_borders = [session_row[cam + '_left'].values[0],
                            session_row[cam + '_top'].values[0],
                            session_row[cam + '_right'].values[0],
                            session_row[cam + '_bottom'].values[0]]
        w = cam_crop_borders[2] - cam_crop_borders[0]
        crop = frame_gray[cam_crop_borders[1]:cam_crop_borders[3], cam_crop_borders[0]:cam_crop_borders[2]]
        if cam in mirrors:
            crop = cv2.flip(crop, 1)
        best = None
        for side, board in boards.items():
            r = detect_charuco(crop, board.board)
            if r and (best is None or len(r[0]) > len(best[1])):
                best = (side, *r)
        if best is None:
            continue
        side, obj, uv, charuco_ids = best
        uv = uv.copy()
        if cam in mirrors:
            uv[:, 0] = w - uv[:, 0]
        uv[:, 0] += cam_crop_borders[0]
        uv[:, 1] += cam_crop_borders[1]

        if prefix is None:
            key = framenum
        else:
            key = (prefix, framenum)
        go = int(skip / 2)
        row = {'framenum': key, 'side': side, 'corners_distorted': uv, 'ids': charuco_ids, 'obj_points': obj}  # "side" is a string representing which board was seen
        rows.append(row)

        go = max(0, go - 1)

    return rows, size


# def detect_charuco(gray, board, min_corners=6):
#     det = cv2.aruco.CharucoDetector(board.board)
#     ch_corners, ch_ids, _, _ = det.detectBoard(gray)
#     if ch_ids is None or len(ch_ids) < min_corners:
#         return None
#     obj, img = board.board.matchImagePoints(ch_corners, ch_ids)
#     return obj.reshape(-1, 3), img.reshape(-1, 2), ch_ids


def detect_video_pts(calibration_video, board, camera, is2sided=False, prefix=None, skip=20, progress=True, min_rows_detected=20):
    # adapted from anipose
    cap = cv2.VideoCapture(calibration_video)

    _, cvid_name = os.path.split(calibration_video)

    if not cap.isOpened():
        raise FileNotFoundError(f'missing video file "{calibration_video}"')

    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = (w, h)

    if length < 10:
        length = int(1e9)
        progress = False
    rows = []

    go = int(skip / 2)

    if progress:
        it = trange(length, ncols=70)
    else:
        it = range(length)

    for framenum in it:
        ret, frame = cap.read()
        if not ret:
            break
        if framenum % skip != 0 and go <= 0:
            continue

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if isinstance(board, CharucoBoard) and not is2sided:
            if 'rm' in cvid_name or 'lm' in cvid_name or 'mirror' in cvid_name:
                ismirrorview = True
            else:
                ismirrorview = False
            if ismirrorview:
                # aruco markers are flipped left-right in the mirror, so need to flip the frame image to detect them
                orig_frame = np.copy(frame)
                frame = cv2.flip(frame, 1)
            charucoCorners, charucoIds, markerCorners, markerIds = detect_markers(frame, board, camera=camera)

            if ismirrorview and charucoCorners is not None and len(charucoCorners) > 0:
                # now need to flip the identified points left-right to match in the original image
                w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                for i_cc, cc in enumerate(charucoCorners):
                    cc_x = np.squeeze(cc)[0]
                    charucoCorners[i_cc, 0, 0] = w - cc_x

            if charucoCorners is not None and len(charucoCorners) > 0:
                if prefix is None:
                    key = framenum
                else:
                    key = (prefix, framenum)
                go = int(skip / 2)
                row = {'framenum': key, 'corners': charucoCorners, 'ids': charucoIds}
                rows.append(row)

            go = max(0, go - 1)

        elif isinstance(board, CharucoBoard) and is2sided:
            # if the board is visible in both views, sometimes the board is flipped left-right, sometimes not. Actually,
            # it will always be flipped in one of the mirrors, always orieneted the right way in one of the mirrors, and
            # in the direct view it depends on whether it's slanted to the left or right
            charucoCorners, charucoIds, markerCorners, markerIds = detect_markers(frame, board, camera=camera)
            if charucoCorners is None:
                # try flipping the image
                frame_flipped = cv2.flip(frame, 1)
                charucoCorners, charucoIds, markerCorners, markerIds = detect_markers(frame_flipped, board, camera=camera)
                if charucoCorners is not None and len(charucoCorners) > 0:
                    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                    for i_cc, cc in enumerate(charucoCorners):
                        cc_x = np.squeeze(cc)[0]
                        charucoCorners[i_cc, 0, 0] = w - cc_x

            if charucoCorners is not None and len(charucoCorners) > 0:
                if prefix is None:
                    key = framenum
                else:
                    key = (prefix, framenum)
                go = int(skip / 2)
                row = {'framenum': key, 'corners': charucoCorners, 'ids': charucoIds}
                rows.append(row)

            go = max(0, go - 1)

        elif isinstance(board, Checkerboard):
            corners, ids = board.detect_image(frame, subpix=True)

            # reorder to make sure that the top left is corner 0

            if corners is not None and len(corners) > 0:
                if prefix is None:
                    key = framenum
                else:
                    key = (prefix, framenum)
                go = int(skip / 2)
                row = {'framenum': key, 'corners': corners, 'ids': ids}
                rows.append(row)

            go = max(0, go - 1)

    cap.release()

    rows = board.fill_points_rows(rows)

    # if not enough rows, save frames for manual point extraction
    if len(rows) < min_rows_detected:
        crop_videos.write_video_frames(calibration_video, img_type='.jpg')

    return rows, size


def test_img(frame, corners):
    corners = np.squeeze(corners)
    fig = plt.figure()
    ax = fig.add_subplot()

    ax.imshow(frame)
    n_corners = np.shape(corners)[0]

    for i_pt in range(n_corners):
        ax.text(corners[i_pt, 0], corners[i_pt, 1], '{:d}'.format(i_pt))

    plt.show()


def reorder_checkerboard_points(corners, size, fliplr):

    # reordeer chessboard corners so first point is top left
    if np.ndim(corners) == 3:
        first_corner = corners[0, 0]
        last_corner = corners[-1, 0]
    else:
        first_corner = corners[0,:]
        last_corner = corners[-1,:]
    num_corners = np.prod(size)

    if not fliplr:
        # what are the relative positions of the first and last points?
        if first_corner[0] < last_corner[0] and first_corner[1] < last_corner[1]:
            # first corner is top left; then it will go left->right (I think)
            # so the order should already be correct
            id_order = np.arange(num_corners)
        elif first_corner[0] > last_corner[0] and first_corner[1] < last_corner[1]:
            # first corner is top right; then it will go down the column (I think)
            # this seems to be working correctly
            id_order = []
            # the first index in size is the row because it always starts counting along the first axis in size
            for i_row in range(size[0]):
                for i_col in range(size[1]):
                    id_order.append((size[1]-i_col-1) * size[0] + i_row)
            id_order = np.array(id_order)
        elif first_corner[0] > last_corner[0] and first_corner[1] > last_corner[1]:
            # first corner is bottom right; then it will go left along the bottom row (I think)
            id_order = []
            # this time the rows are the second index in size
            for i_row in range(size[1]):
                for i_col in range(size[0]):
                    id_order.append(((size[1]-i_row) * size[0]) - i_col - 1)
            id_order = np.array(id_order)
        elif first_corner[0] < last_corner[0] and first_corner[1] > last_corner[1]:
            # first corner is bottom left; then it will go up along the left column (I think)
            id_order = []
            # this time the rows are the first index in size because going up the columns
            for i_row in range(size[0]):
                for i_col in range(size[1]):
                    id_order.append((size[0] * (i_col+1)) - i_row - 1)
            id_order = np.array(id_order)

    else:
        # the points have been flipped left-right, meaning that the points order has also flipped
        # what are the relative positions of the first and last points?
        if first_corner[0] < last_corner[0] and first_corner[1] < last_corner[1]:
            # first corner is top left; should be going from left to right and down. Want them to start at top right
            # and go left then down(I think)
            id_order = []
            # since it's going top-->bottom, first index in size is the number of rows
            for i_row in range(size[1]):
                for i_col in range(size[0]):
                    id_order.append((size[0] - i_col - 1) + (i_row * size[0]))
            id_order = np.array(id_order)
        elif first_corner[0] > last_corner[0] and first_corner[1] < last_corner[1]:
            # first corner is top right; then it will go down the column (I think)
            id_order = []
            # since it's going right-->left, first index in size is the number of columns
            for i_row in range(size[0]):
                for i_col in range(size[1]):
                    id_order.append((i_col * size[0]) + i_row)
            id_order = np.array(id_order)
        elif first_corner[0] > last_corner[0] and first_corner[1] > last_corner[1]:
            # first corner is bottom right; then it will go left along the bottom row (I think)
            id_order = []
            # first index in size is the number of columns
            for i_row in range(size[1]):
                for i_col in range(size[0]):
                    id_order.append((size[0] * size[1] - i_row * size[0]) - (size[0] - i_col))
            id_order = np.array(id_order)
        elif first_corner[0] < last_corner[0] and first_corner[1] > last_corner[1]:
            # first corner is bottom left; then it will go up along the left column (I think)
            id_order = []
            # since it's going bottom-->top, first index in size is the number of rows
            for i_row in range(size[0]):
                for i_col in range(size[1]):
                    id_order.append((size[1] * size[0] - i_row - 1) - size[0] * i_col)
            id_order = np.array(id_order)

    reordered_corners = np.array([corners[ii, :] for ii in id_order])

    return reordered_corners


def reorder_checkerboard_points_anipose(corners, size, fliplr):

    # reorder chessboard corners so first point is top left
    if np.ndim(corners) == 3:
        first_corner = corners[0, 0]
        last_corner = corners[-1, 0]
    else:
        first_corner = corners[0,:]
        last_corner = corners[-1,:]
    num_corners = np.prod(size)

    if not fliplr:
        # what are the relative positions of the first and last points?
        if first_corner[0] < last_corner[0] and first_corner[1] < last_corner[1]:
            # first corner is top left; then it will go left->right (I think)
            # so the order should already be correct
            id_order = np.arange(num_corners)
        elif first_corner[0] > last_corner[0] and first_corner[1] < last_corner[1]:
            # first corner is top right; then it will go down the column (I think)
            # this seems to be working correctly
            id_order = []
            # the first index in size is the row because it always starts counting along the first axis in size
            for i_row in range(size[0]):
                for i_col in range(size[1]):
                    id_order.append((size[1]-i_col-1) * size[0] + i_row)
            id_order = np.array(id_order)
        elif first_corner[0] > last_corner[0] and first_corner[1] > last_corner[1]:
            # first corner is bottom right; then it will go left along the bottom row (I think)
            id_order = []
            # this time the rows are the second index in size
            for i_row in range(size[1]):
                for i_col in range(size[0]):
                    id_order.append(((size[1]-i_row) * size[0]) - i_col - 1)
            id_order = np.array(id_order)
        elif first_corner[0] < last_corner[0] and first_corner[1] > last_corner[1]:
            # first corner is bottom left; then it will go up along the left column (I think)
            id_order = []
            # this time the rows are the first index in size because going up the columns
            for i_row in range(size[0]):
                for i_col in range(size[1]):
                    id_order.append((size[0] * (i_col+1)) - i_row - 1)
            id_order = np.array(id_order)

    else:
        # the points have been flipped left-right, meaning that the points order has also flipped
        # what are the relative positions of the first and last points?
        if first_corner[0] < last_corner[0] and first_corner[1] < last_corner[1]:
            # first corner is top left; this means it used to be top right; then it will go top->bottom (I think)
            id_order = []
            # since it's going top-->bottom, first index in size is the number of rows
            for i_row in range(size[0]):
                for i_col in range(size[1]):
                    id_order.append((size[0] * i_col) + i_row)
            id_order = np.array(id_order)
        elif first_corner[0] > last_corner[0] and first_corner[1] < last_corner[1]:
            # first corner is top right; this means it used to be top left; then it will go right to left (I think)
            id_order = []
            # since it's going right-->left, first index in size is the number of columns
            for i_row in range(size[1]):
                for i_col in range(size[0]):
                    id_order.append(i_row * size[0] + (size[0] - i_col - 1))
            id_order = np.array(id_order)
        elif first_corner[0] > last_corner[0] and first_corner[1] > last_corner[1]:
            # first corner is bottom right; this means it used to be bottom left; then it will go up the columns (I think)
            id_order = []
            # since it's going bottom-->top, first index in size is the number of rows
            for i_row in range(size[0]):
                for i_col in range(size[1]):
                    id_order.append(np.prod(size) - i_col * size[0] - i_row - 1)
            id_order = np.array(id_order)
        elif first_corner[0] < last_corner[0] and first_corner[1] > last_corner[1]:
            # first corner is bottom left; this means it used to be bottom right; then it will go left to right (I think)
            id_order = []
            # since it's going left-->right, first index in size is the number of columns
            for i_row in range(size[1]):
                for i_col in range(size[0]):
                    id_order.append((size[1] * (size[0]-i_row-1)) + i_col)
            id_order = np.array(id_order)

    reordered_corners = np.array([corners[ii, :] for ii in id_order])

    return reordered_corners


def detect_image(image, board, subpix=True):
    # adapted from anipose
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    size = (board.squaresX, board.squaresY)

    pattern_was_found, corners = cv2.findChessboardCorners(gray, size, self.DETECT_PARAMS)

    if corners is not None:

        if subpix:
            corners = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), self.SUBPIX_CRITERIA)

def CharucoBoardObject_from_AniposeBoard(board):
    # to create a CharucoDetector object need an aruco.CharucoBoard object
    ch_board = aruco.CharucoBoard((board.squaresX, board.squaresY),
                                   board.square_length,
                                   board.marker_length,
                                   board.dictionary)

    return ch_board


def unsharp_mask(image, kernel_size=(5, 5), sigma=1.0, amount=1.0, threshold=0):
    """Return a sharpened version of the image, using an unsharp mask."""
    blurred = cv2.GaussianBlur(image, kernel_size, sigma)
    sharpened = float(amount + 1) * image - float(amount) * blurred
    sharpened = np.maximum(sharpened, np.zeros(sharpened.shape))
    sharpened = np.minimum(sharpened, 255 * np.ones(sharpened.shape))
    sharpened = sharpened.round().astype(np.uint8)
    if threshold > 0:
        low_contrast_mask = np.absolute(image - blurred) < threshold
        np.copyto(sharpened, image, where=low_contrast_mask)
    return sharpened


def detect_markers(image, board, camera=None, refine=True):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    params = aruco.DetectorParameters()

    # values taken from anipose detect_markers function in board class
    params.cornerRefinementMethod = aruco.CORNER_REFINE_CONTOUR
    params.adaptiveThreshWinSizeMin = 100
    params.adaptiveThreshWinSizeMax = 700
    params.adaptiveThreshWinSizeStep = 50
    # params.minMarkerPerimeterRate = 0.05
    params.adaptiveThreshConstant = 0

    ch_detector = aruco.CharucoDetector(board.board)
    ar_detector = aruco.ArucoDetector(board.board.getDictionary(), detectorParams=params)

    markerCorners, markerIds, rejectedImgPoints = ar_detector.detectMarkers(gray)
    temp = unsharp_mask(gray, sigma=1., amount=4.)
    # a,b,c = ar_detector.detectMarkers(temp)

    if refine:
        # detectedCorners, detectedIds, rejectedCorners, recoveredIdxs = \
        #     aruco.refineDetectedMarkers(gray, board.board, charucoCorners, charucoIds,
        #                                 rejectedImgPoints,
        #                                 K, D,
        #                                 parameters=params)
        detectedCorners, detectedIds, rejectedCorners, recoveredIdxs = ar_detector.refineDetectedMarkers(gray, board.board, markerCorners, markerIds, rejectedImgPoints)
        # d,e,f,g = ar_detector.refineDetectedMarkers(temp, board.board, a, b, c)
    else:
        detectedCorners, detectedIds = markerCorners, markerIds

    charucoCorners, charucoIds, markerCorners, markerIds  = ch_detector.detectBoard(gray, markerCorners=detectedCorners, markerIds=detectedIds)
    # charuco_img = aruco.drawDetectedCornersCharuco(gray, charucoCorners, charucoIds, (255, 0, 0))

    # todo: do we need to refine the detected corners?
    # if np.shape(charucoCorners)[0] < 30:
    #     fig = plt.figure()
    #     ax = fig.add_subplot()
    #
    #     fig2 = plt.figure()
    #     ax2 = fig2.add_subplot()
    #
    #     detect_markers_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    #     detect_markers_img = aruco.drawDetectedMarkers(detect_markers_img, detectedCorners, detectedIds)
    #     ax2.imshow(detect_markers_img)
    #
    #     detect_charuco_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    #     detect_charuco_img = aruco.drawDetectedCornersCharuco(detect_charuco_img, charucoCorners, charucoIds)
    #     ax.imshow(detect_charuco_img)

    return charucoCorners, charucoIds, markerCorners, markerIds


def calibrate_Burgess_session(calibration_data_name, vid_pair, parent_directories, num_frames_for_intrinsics=50, min_frames_for_intrinsics=10, num_frames_for_stereo=20, min_frames_for_stereo=5, use_undistorted_pts_for_stereo_cal=True):
    '''

    :param calibration_data_name:
    :param num_frames_for_intrinsics:
    :param min_frames_for_intrinsics: minimum number of frames to use for intrinsics calibration (if number of valid frames
        is less than num_frames_for_intrinsics, it will use all available frames. If min_frames_for_intrinsics is greater
        than the number of available frames, calibration will be skipped).
    :return:
    '''

    # create video objects for each calibration_video
    vid_obj = []
    for i_vid, vid_name in enumerate(vid_pair):
        vid_obj.append(cv2.VideoCapture(vid_name))

    FFM_tolerance = 0.1
    CALIBRATION_FLAGS = cv2.CALIB_FIX_PRINCIPAL_POINT + cv2.CALIB_ZERO_TANGENT_DIST + cv2.CALIB_FIX_ASPECT_RATIO
    STEREO_FLAGS = cv2.CALIB_FIX_INTRINSIC + cv2.CALIB_FIX_PRINCIPAL_POINT
    # initialize camera intrinsics to have an aspect ratio of 1 and assume the center of the 1280 x 1024 field is [639.5, 511.5]
    init_mtx = np.array([[1100, 0, 639.5],[0, 1100, 511.5],[0, 0, 1]])
    cal_data = skilled_reaching_io.read_pickle(calibration_data_name)

    num_cams = len(cal_data['cam_objpoints'])
    if 'mtx' not in cal_data.keys():
        # if there isn't already an intrinsic calibration, initialize lists for camera intrinsic matrices (mtx),
        # distortion coefficients, and number of frames used to calculate intrinsics
        cal_data['mtx'] = []
        cal_data['dist'] = []
        cal_data['frame_nums_for_intrinsics'] = []
    for i_cam in range(num_cams):
        current_cam = cal_data['calvid_metadata'][i_cam]['cam_num']

        session_date_string = navigation_utilities.datetime_to_string_for_fname(
            cal_data['calvid_metadata'][i_cam]['session_datetime'])
        # if intrinsics have already been calculated for this camera, skip
        if i_cam < len(cal_data['mtx']):
            # this camera number is smaller than the number of cameras for which intrinsics have been stored
            # since this one has already been calculated, skip
            print('intrinsics already calculated for {}, camera {:02d}'.format(session_date_string, current_cam))
            continue

        print('working on {}, camera {:02d} intrinsics calibration'.format(session_date_string, current_cam))

        # select num_frames_for_intrinsics evenly spaced frames
        cam_objpoints = cal_data['cam_objpoints'][i_cam]
        cam_imgpoints = cal_data['cam_imgpoints'][i_cam]

        total_valid_frames = np.shape(cam_objpoints)[0]
        num_frames_to_use = min(num_frames_for_intrinsics, total_valid_frames)
        if num_frames_to_use < min_frames_for_intrinsics:
            mtx = np.zeros((3, 3))
            dist = np.zeros((1, 5))
            frame_numbers = []
        else:
            objpoints_for_intrinsics, imgpoints_for_intrinsics, frame_numbers = select_cboards_for_calibration(cam_objpoints, cam_imgpoints, num_frames_to_use)

            # todo: consider testing for poorly-identified chessboard points
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints_for_intrinsics,
                                                       imgpoints_for_intrinsics,
                                                       cal_data['im_size'][i_cam],
                                                       init_mtx,
                                                       None,
                                                       flags=CALIBRATION_FLAGS)
            intrinsics_frames = np.shape(objpoints_for_intrinsics)[0]
            valid_frames = cal_data['valid_frames'][i_cam]
            for i_frame in range(intrinsics_frames):
                pp = test_reprojection(objpoints_for_intrinsics[i_frame], imgpoints_for_intrinsics[i_frame], mtx, rvecs[i_frame], tvecs[i_frame], dist)
                cur_frame = [ii for ii, vf in enumerate(valid_frames) if vf == True][frame_numbers[i_frame]]
                vid_obj[i_cam].set(cv2.CAP_PROP_POS_FRAMES, cur_frame)
                ret, cur_img = vid_obj[i_cam].read()

                if current_cam == 1:
                    # rotate the image 180 degrees
                    cur_img = cv2.rotate(cur_img, cv2.ROTATE_180)

                # comment in to check that checkerboard points were correctly identified
                # corners_img = cv2.drawChessboardCorners(cur_img, cal_data['cb_size'], imgpoints_for_intrinsics[i_frame], True)
                # reproj_img = cv2.drawChessboardCorners(corners_img, cal_data['cb_size'], pp, False)
                #
                # img_name = '/home/levlab/Public/mouse_SR_videos_to_analyze/mouse_SR_calibration_data/test_frame_{}_cam{:02d}_frame{:03d}.jpg'.format(session_date_string, current_cam, cur_frame)
                # cv2.imwrite(img_name, reproj_img)

        cal_data['mtx'].append(np.copy(mtx))
        cal_data['dist'].append(np.copy(dist))
        cal_data['frame_nums_for_intrinsics'].append(frame_numbers)

        skilled_reaching_io.write_pickle(calibration_data_name, cal_data)

    # now perform stereo calibration if not already done
    # num_frames_for_stereo = 20, min_frames_for_stereo = 5
    if 'E_from_F' in cal_data.keys():
        print('stereo calibration with findFundamentalMat already calculated for {}'.format(session_date_string))
        return
    stereo_objpoints = cal_data['stereo_objpoints']
    stereo_imgpoints_ud, stereo_imgpoints_ud_norm = undistort_stereo_cbcorners(cal_data['stereo_imgpoints'], cal_data)

    cal_data['stereo_imgpoints_ud_norm'] = stereo_imgpoints_ud_norm
    cal_data['stereo_imgpoints_ud'] = stereo_imgpoints_ud
    cal_data['use_undistorted_pts_for_stereo_cal'] = use_undistorted_pts_for_stereo_cal
    if use_undistorted_pts_for_stereo_cal:
        stereo_imgpoints_for_calibration = cal_data['stereo_imgpoints_ud']
        stereo_imgpoints_for_calibration_norm = cal_data['stereo_imgpoints_ud_norm']
        dist = [np.zeros(5) for i_cam in range(num_cams)]   # points have already been undistorted, so don't undistort again during calibration
    else:
        stereo_imgpoints_for_calibration = cal_data['stereo_imgpoints']
        dist = cal_data['dist']
    num_stereo_pairs = np.shape(stereo_objpoints)[0]
    num_frames_to_use = min(num_frames_for_stereo, num_stereo_pairs)
    objpoints, imgpoints_ud, stereo_frame_idx = select_cboards_for_stereo_calibration(stereo_objpoints, stereo_imgpoints_for_calibration, num_frames_to_use)
    objpoints, imgpoints_ud_norm, stereo_frame_idx = select_cboards_for_stereo_calibration(stereo_objpoints,
                                                                                      stereo_imgpoints_for_calibration_norm,
                                                                                      num_frames_to_use)
    frames_for_stereo_calibration = [sf_idx for sf_idx in cal_data['stereo_frames']]

    mtx = cal_data['mtx']

    im_size = cal_data['im_size']
    # im_size must be the same for both cameras
    if all([ims == im_size[0] for ims in im_size]) and num_frames_to_use >= min_frames_for_stereo:
        # all images have the same size
        print('working on stereo calibration for {}'.format(session_date_string))
        ret, mtx1, dist1, mtx2, dist2, R_st, T_st, E_st, F_st = cv2.stereoCalibrate(objpoints, imgpoints_ud[0], imgpoints_ud[1], mtx[0], dist[0], mtx[1], dist[1], im_size[0], flags=STEREO_FLAGS)
        # hold on to above line for comparison, but may be able to eliminate it if findfundamentalmat works better

        # try recalculating using findFundamentalMat
        all_imgpts_reshaped = [np.reshape(im_pts, (-1, 2)) for im_pts in stereo_imgpoints_for_calibration]
        all_imgpts_norm_reshaped = [np.reshape(im_pts, (-1, 2)) for im_pts in stereo_imgpoints_for_calibration_norm]
        # imgpts_reshaped = [np.reshape(im_pts, (-1, 2)) for im_pts in imgpoints]
        # F_ffm, ffm_mask = cv2.findFundamentalMat(imgpts_reshaped[0], imgpts_reshaped[1], cv2.FM_RANSAC, FFM_tolerance,
        #                                          0.999)
        F_ffm, ffm_mask = cv2.findFundamentalMat(all_imgpts_reshaped[0], all_imgpts_reshaped[1], cv2.FM_RANSAC, FFM_tolerance, 0.999)
        F_ffm_norm, ffm_norm_mask = cv2.findFundamentalMat(all_imgpts_norm_reshaped[0], all_imgpts_norm_reshaped[1], cv2.FM_RANSAC,
                                                 FFM_tolerance, 0.999)
        E, E_mask = cv2.findEssentialMat(all_imgpts_reshaped[0], all_imgpts_reshaped[1], cal_data['mtx'][0], None,
                                         cal_data['mtx'][1], None, cv2.FM_RANSAC, 0.999, 0.1)
        E_norm, E_norm_mask = cv2.findEssentialMat(all_imgpts_norm_reshaped[0], all_imgpts_norm_reshaped[1], np.identity(3), None,
                                         np.identity(3), None, cv2.FM_RANSAC, 0.999, 0.1)
        # E_ffm = mtx[1].T @ F_ffm @ mtx[0]
        F_from_E = np.linalg.inv(cal_data['mtx'][1].T) @ E @ np.linalg.inv(cal_data['mtx'][0])
        E_from_F = cal_data['mtx'][1].T @ F_ffm @ cal_data['mtx'][0]

        # convert to normalized coordinates for pose recovery
        stereo_ud_norm = []
        stereo_ud = []
        stereo_ud_norm_for_T = []
        stereo_ud_for_T = []
        for i_cam in range(2):
            pts = np.array(cal_data['stereo_imgpoints'][i_cam])
            framepts_ud_norm = [cv2.undistortPoints(frame_pts, mtx[i_cam], cal_data['dist'][i_cam]) for frame_pts in pts]
            framepts_ud = [cvb.unnormalize_points(fpts_ud_norm, mtx[i_cam]) for fpts_ud_norm in framepts_ud_norm]
            num_frames = np.shape(framepts_ud)[0]
            pts_per_frame = np.shape(framepts_ud)[1]
            pts_r = np.reshape(pts, (-1, 2))
            pts_ud_norm = cv2.undistortPoints(pts_r, mtx[i_cam], cal_data['dist'][i_cam])
            pts_ud = cvb.unnormalize_points(pts_ud_norm, mtx[i_cam])
            stereo_ud_norm.append(pts_ud_norm)
            stereo_ud.append(pts_ud)
            stereo_ud_norm_for_T.append(framepts_ud_norm)

            for i_frame, fpts in enumerate(framepts_ud):
                framepts_ud[i_frame] = np.reshape(fpts, (pts_per_frame, 1, 2))
            stereo_ud_for_T.append(framepts_ud)
        # select 2000 points at random for chirality check (using all the points takes a really long time)
        num_pts = np.shape(pts_ud)[0]
        pt_idx = np.random.randint(0, num_pts, 2000)
        _, R_from_E, T_Eunit, ffm_msk = cv2.recoverPose(E, stereo_ud[0][pt_idx, :], stereo_ud[1][pt_idx, :], cal_data['mtx'][0])
        _, R_from_F, T_Funit, ffm_msk = cv2.recoverPose(E_from_F, stereo_ud[0][pt_idx, :], stereo_ud[1][pt_idx, :],
                                                       cal_data['mtx'][0])
        _, R_norm, T_norm_unit, ffm_msk = cv2.recoverPose(E_norm, stereo_ud_norm[0][pt_idx, :], stereo_ud_norm[1][pt_idx, :],
                                                np.identity(3))
        norm_mtx = [np.identity(3) for i_cam in range(2)]
        T_norm = estimate_T_from_ffm(stereo_objpoints, stereo_ud_norm_for_T, im_size, norm_mtx, R_norm)
        T_from_E = estimate_T_from_ffm(stereo_objpoints, stereo_ud_for_T, im_size, mtx, R_from_E)
        T_from_F = estimate_T_from_ffm(stereo_objpoints, stereo_ud_for_T, im_size, mtx, R_from_F)
        # WORKING HERE - NEED TO GET UNDISTORTED AND NORMALIZED POINTS IN CORRECT FORMAT FOR CALIBRATION IN estimate_T_from_ffm
        # todo: consider using ffm_mask to identify inliers for redoing camera calibration and repeating...
    else:
        ret = False
        # mtx1 = np.zeros((3, 3))
        # mtx2 = np.zeros((3, 3))
        # dist1 = np.zeros((1, 5))
        # dist2 = np.zeros((1, 5))
        R_from_E = np.zeros((3, 3))
        R_from_F = np.zeros((3, 3))
        R_norm = np.zeros((3, 3))
        E_norm = np.zeros((3, 3))
        # T = np.zeros((3, 1))
        T_from_F = np.zeros((3, 1))
        T_from_E = np.zeros((3, 1))
        T_norm = np.zeros((3, 1))
        T_norm_unit = np.zeros((3, 1))
        E = np.zeros((3, 3))
        F = np.zeros((3, 3))
        F_ffm = np.zeros((3, 3))
        F_ffm_norm = np.zeros((3, 3))
        # E_ffm = np.zeros((3, 3))
        # R_ffm = np.zeros((3, 3))
        T_Eunit = np.zeros((3, 1))
        T_Funit = np.zeros((3, 1))
        # ffm_mask = None
        T_st = np.zeros((3, 1))
        R_st = np.zeros((3, 3))
        F_st = np.zeros((3, 3))
        E_st = np.zeros((3, 3))
        F_from_E = np.zeros((3, 3))
        E_from_F = np.zeros((3, 3))

    cal_data['R_from_E'] = R_from_E
    cal_data['T_Eunit'] = T_Eunit
    cal_data['T_Funit'] = T_Funit
    cal_data['T_norm'] = T_norm
    cal_data['T_norm_unit'] = T_norm_unit
    # cal_data['T_unit'] = T_unit
    cal_data['T_st'] = T_st
    cal_data['R_st'] = R_st
    cal_data['F_st'] = F_st
    cal_data['E_st'] = E_st
    cal_data['E'] = E
    cal_data['F_from_E'] = F_from_E
    cal_data['E_norm'] = E_norm
    cal_data['R_norm'] = R_norm
    cal_data['F_ffm'] = F_ffm
    cal_data['F_ffm_norm'] = F_ffm_norm
    cal_data['E_from_F'] = E_from_F
    cal_data['R_from_F'] = R_from_F
    cal_data['T_from_F'] = T_from_F
    cal_data['T_from_E'] = T_from_E
    # cal_data['E_ffm'] = E_ffm
    # cal_data['ffm_mask'] = ffm_mask
    # cal_data['R_ffm'] = R_ffm
    # cal_data['T_ffm'] = T_ffm
    cal_data['frames_for_stereo_calibration'] = frames_for_stereo_calibration   # frame numbers in original calibration video used for the stereo calibration
    # if valid_frames[0][i_frame] and valid_frames[1][i_frame]:
    #     # checkerboards were identified in matching frames
    #     stereo_objpoints.append(objp)
    #     for i_vid, corner_pts in enumerate(corners2):
    #         stereo_imgpoints[i_vid].append(corner_pts)
    # if num_frames_to_use >= min_frames_for_stereo:
    #     check_Rs(cal_data)
    skilled_reaching_io.write_pickle(calibration_data_name, cal_data)
    # if num_frames_to_use >= min_frames_for_stereo:
    #     cal_metadata = navigation_utilities.parse_optitrack_calibration_data_name(calibration_data_name)
    #     show_cal_images_with_epilines(cal_metadata, parent_directories, plot_undistorted=True)


    # check if calibration worked
    # num_valid_stereo_pairs = np.shape(cal_data['stereo_imgpoints'])[1]
    # for stereo_idx in range(num_valid_stereo_pairs):
    #     frame_num = cal_data['stereo_frames'][stereo_idx]
    #     projPoints = []
    #     for i_cam in range(num_cams):
    #         projPoints.append(cal_data['stereo_imgpoints'][i_cam][stereo_idx])
    #         projPoints[i_cam] = np.squeeze(projPoints[i_cam]).T
    #
    #     print('frame number {:d}'.format(frame_num))
    #     worldpoints = triangulate_points(cal_data, projPoints, frame_num)


def undistort_stereo_cbcorners(stereo_imgpoints, cal_data):

    # stereo_imgpoints is a num_cams element list of num_valid_frames element lists containing num_points x 1 x 2 arrays

    num_cams = np.shape(stereo_imgpoints)[0]
    num_valid_frames = np.shape(stereo_imgpoints)[1]

    stereo_imgpoints_ud = [[] for i_cam in range(num_cams)]
    stereo_imgpoints_ud_norm = [[] for i_cam in range(num_cams)]

    np.zeros(np.shape(stereo_imgpoints))   # make sure data type is consistent

    for i_cam in range(num_cams):

        mtx = cal_data['mtx'][i_cam]
        dist = cal_data['dist'][i_cam]

        for i_frame in range(num_valid_frames):

            cur_pts = stereo_imgpoints[i_cam][i_frame]
            cur_pts_udnorm = cv2.undistortPoints(cur_pts, mtx, dist)
            cur_pts_ud = cvb.unnormalize_points(cur_pts_udnorm, mtx)
            cur_pts_ud = cur_pts_ud.reshape((-1, 1, 2)).astype('float32')

            stereo_imgpoints_ud_norm[i_cam].append(cur_pts_udnorm)
            stereo_imgpoints_ud[i_cam].append(cur_pts_ud)

    return stereo_imgpoints_ud, stereo_imgpoints_ud_norm


def test_reprojection(objpoints, imgpoints, mtx, rvec, tvec, dist):

    # rvec = np.array([0., 0., 0.])
    projected_pts, _ = cv2.projectPoints(objpoints, rvec, tvec, mtx, dist)
    return projected_pts


def select_cboards_for_calibration(objpoints, imgpoints, num_frames_to_extract):

    total_frames = np.shape(objpoints)[0]
    frame_spacing = int(total_frames/num_frames_to_extract)

    selected_objpoints = objpoints[::frame_spacing]
    selected_imgpoints = imgpoints[::frame_spacing]

    frame_numbers = range(0, total_frames, frame_spacing)

    return selected_objpoints, selected_imgpoints, frame_numbers


def select_cboards_for_stereo_calibration(objpoints, imgpoints, num_frames_to_extract):

    total_frames = np.shape(objpoints)[0]

    if num_frames_to_extract == 0:
        frame_numbers = []
        selected_objpoints = []
        selected_imgpoints = []
    else:
        frame_spacing = int(total_frames/num_frames_to_extract)
        frame_numbers = range(0, total_frames, frame_spacing)

        selected_objpoints = objpoints[::frame_spacing]
        selected_imgpoints = [ip[::frame_spacing] for ip in imgpoints]

    return selected_objpoints, selected_imgpoints, frame_numbers


def triangulate_points(cal_data, projPoints, frame_num, parent_directories):
    cal_data_parent = parent_directories['cal_data_parent']

    # first, create projMatr1 and projMatr2 (3 x 4 projection matrices for each camera) for each camera
    mtx = cal_data['mtx']
    dist = cal_data['dist']
    num_cams = len(mtx)

    # undistort points, which should give results in normalized coordinates
    ud_pts = [cv2.undistortPoints(projPoints[i_cam], mtx[i_cam], dist[i_cam]) for i_cam in range(num_cams)]

    num_pts = np.shape(projPoints)[2]
    reshaped_pts = [np.zeros((1, num_pts, 2)) for ii in range(2)]
    projPoints_array = []
    newpoints = [[], []]
    for ii in range(2):
        projPoints_array.append(np.squeeze(np.array([projPoints[ii]]).T))
        reshaped_pts[ii][0,:,:] = projPoints_array[ii]
    newpoints[0], newpoints[1] = cv2.correctMatches(cal_data['F_ffm'], reshaped_pts[0], reshaped_pts[1])
    newpoints = [np_array.astype('float32') for np_array in newpoints]

    new_cornerpoints = [np.squeeze(newpoints[ii]) for ii in range(2)]

    # for i_cam in range(2):
    #     session_date_string = navigation_utilities.datetime_to_string_for_fname(
    #         cal_data['calvid_metadata'][i_cam]['session_datetime'])
    #     test_img_dir = os.path.join(cal_data_parent, 'corner_images', session_date_string,
    #                                  'cam{:02d}'.format(cal_data['calvid_metadata'][i_cam]['cam_num']))
    #
    #     test_img_name = os.path.join(test_img_dir,
    #                                  'test_cboard_{}_cam{:02d}_frame{:04d}.jpg'.format(session_date_string,
    #                                                                                cal_data['calvid_metadata'][i_cam]['cam_num'],
    #                                                                                frame_num))

        # cboard_img = cv2.imread(test_img_name)
        # new_name = os.path.join(test_img_dir, 'refined_pts_{}_cam{:02d}_frame{:04d}.jpg'.format(session_date_string,
        #                                                                            cal_data['calvid_metadata'][i_cam]['cam_num'],
        #                                                                            frame_num))
        # new_img = cv2.drawChessboardCorners(cboard_img, cal_data['cb_size'], np.reshape(new_cornerpoints[ii], (70, 1, 2)), False)
        # try:
        #     cv2.imwrite(new_name, new_img)
        # except:
        #     pass

    # nudp1, nudp2 = cv2.correctMatches(cal_data['F'], ud_pts[0], ud_pts[1])

    projMatr1 = np.eye(3, 4)
    # projMatr2 = np.hstack((cal_data['R'], -np.dot(cal_data['R'].T, cal_data['T'])))
    projMatr2 = np.hstack((cal_data['R'], cal_data['T']))

    points4D = cv2.triangulatePoints(projMatr1, projMatr2, ud_pts[0], ud_pts[1])
    # fig=plt.figure()
    # ax0 = fig.add_subplot(1,2,1)
    # ax1 = fig.add_subplot(1,2,2)
    # ud_plot = [np.squeeze(ud_pts[i_cam]) for i_cam in range(2)]
    # ax0.scatter(ud_plot[0][:,0], ud_plot[0][:,1])
    # ax1.scatter(ud_plot[1][:, 0], ud_plot[1][:, 1])
    #
    # ax0.invert_yaxis()
    # ax1.invert_yaxis()
    #
    # plt.show()

    worldpoints = np.squeeze(cv2.convertPointsFromHomogeneous(points4D.T))

    #project worldpoints back to original images
    projected_pts = []
    unnorm_pts = []
    for i_cam in range(2):
        # mtx = cal_data['mtx'][i_cam]
        # dist = cal_data['dist'][i_cam]
        if i_cam == 0:
            rvec = np.zeros((3, 1))
            tvec = np.zeros((3, 1))
        else:
            rvec, _ = cv2.Rodrigues(cal_data['R'])
            # tvec = -np.dot(cal_data['R'].T, cal_data['T'])
            tvec = cal_data['T']

        proj_pts, _ = cv2.projectPoints(worldpoints, rvec, tvec, mtx[i_cam], dist[i_cam])
        projected_pts.append(np.squeeze(proj_pts))

        ud_pts_array = np.squeeze(ud_pts[i_cam])
        unnorm_pts.append(cvb.unnormalize_points(ud_pts_array, mtx[i_cam]))

    # fig = plt.figure()
    # ax0 = fig.add_subplot(1, 3, 1)
    # ax1 = fig.add_subplot(1, 3, 2)
    # ax3d = fig.add_subplot(1, 3, 3, projection='3d')
    #
    # ax0.scatter(projPoints_array[0][:, 0], projPoints_array[0][:, 1])
    # ax0.scatter(projected_pts[0][:,0], projected_pts[0][:,1],color='r',marker='+')
    # ax0.scatter(unnorm_pts[0][:,0], unnorm_pts[0][:,1],color='g',marker='*')
    # ax0.scatter(projPoints_array[0][:2, 0], projPoints_array[0][:2, 1],color='m')
    # ax0.set_xlim((0, 1280))
    # ax0.set_ylim((0, 1024))
    # ax0.invert_yaxis()
    # ax1.scatter(projPoints_array[1][:, 0], projPoints_array[1][:, 1])
    # ax1.scatter(projected_pts[1][:, 0], projected_pts[1][:, 1], color='r',marker='+')
    # ax1.scatter(unnorm_pts[1][:, 0], unnorm_pts[1][:, 1], color='g', marker='*')
    # ax1.scatter(projPoints_array[1][:2, 0], projPoints_array[1][:2, 1], color='m')
    # ax1.set_xlim((0, 1280))
    # ax1.set_ylim((0, 1024))
    # ax1.invert_yaxis()
    # ax3d.scatter(worldpoints[:, 0], worldpoints[:, 1], worldpoints[:, 2])
    # ax3d.scatter(worldpoints[:2, 0], worldpoints[:2, 1], worldpoints[:2, 2], color='m')
    # ax3d.set_xlabel('x')
    # ax3d.set_ylabel('y')
    # ax3d.set_zlabel('z')
    # plt.show()

    return worldpoints


def camera_calibration_from_mirror_vids(calibration_data, calibration_summary_name):

    CALIBRATION_FLAGS = cv2.CALIB_FIX_PRINCIPAL_POINT + cv2.CALIB_ZERO_TANGENT_DIST

    cb_size = calibration_data['cb_size']
    im_size = calibration_data['orig_im_size']
    vf = calibration_data['valid_frames']
    num_frames = np.shape(vf)[1]

    views = [cvmd['view'] for cvmd in calibration_data['cropped_vid_metadata']]
    # Prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    cbrow = cb_size[0]
    cbcol = cb_size[1]
    objp = np.zeros((cbrow * cbcol, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cbcol, 0:cbrow].T.reshape(-1, 2)

    # loop through all 3 views, find all valid images, translate them into the full image, perform the calibration

    full_view_imgpoints = []
    for i_view, view in enumerate(views):
        imgpoints = np.array(calibration_data['cam_imgpoints'][i_view])
        crop_params = calibration_data['cropped_vid_metadata'][i_view]['crop_params']

        # translate checkerboard points to the original image
        this_view_imgpoints = imgpoints
        this_view_imgpoints[:,:,:,0] = imgpoints[:,:,:,0] + crop_params[0] - 1
        this_view_imgpoints[:,:,:,1] = imgpoints[:,:,:,1] + crop_params[2] - 1

        full_view_imgpoints.append(this_view_imgpoints)

    all_imgpoints = np.concatenate([ip for ip in full_view_imgpoints])
    num_valid_cb = np.shape(all_imgpoints)[0]
    all_objpoints = [objp for ii in range(num_valid_cb)]

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(all_objpoints, all_imgpoints, im_size, None, None, flags=CALIBRATION_FLAGS)
    calibration_data['camera_intrinsics'] = {'mtx': mtx, 'dist': dist}

    skilled_reaching_io.write_pickle(calibration_summary_name, calibration_data)

    return calibration_data


def estimate_T_from_ffm(objpoints, stereo_imgpoints_ud, im_size, mtx, R, max_frames_to_use=200):
    CALIBRATION_FLAGS = cv2.CALIB_FIX_PRINCIPAL_POINT + cv2.CALIB_ZERO_TANGENT_DIST + cv2.CALIB_USE_INTRINSIC_GUESS
    num_cams = np.shape(stereo_imgpoints_ud)[0]
    # pts_per_frame = np.shape(stereo_imgpoints_ud)[2]
    num_frames = np.shape(stereo_imgpoints_ud)[1]
    # dist = np.zeros((1, 5))

    rv = []
    tv = []
    if max_frames_to_use >= num_frames:
        frames_idx = list(range(num_frames))
    else:
        frames_idx = np.random.randint(0, num_frames, max_frames_to_use)
    for i_cam in range(num_cams):
        stereo_ud_for_calibration = [stereo_imgpoints_ud[i_cam][f_idx].astype('float32') for f_idx in frames_idx]
        objpoints_for_calibration = [objpoints[f_idx] for f_idx in frames_idx]
        ret, new_mtx, new_dist, rvecs, tvecs = cv2.calibrateCamera(objpoints_for_calibration,
                                                                   stereo_ud_for_calibration,
                                                                   im_size[i_cam],
                                                                   mtx[i_cam],
                                                                   None,
                                                                   flags=CALIBRATION_FLAGS)

        rv.append(np.squeeze(np.array(rvecs)))
        tv.append(np.squeeze(np.array(tvecs)))

    # compute T as T2 - R @ T1, where T1 are the translation vectors for each checkerboard for camera 1, and T2 are the
    # translation vectors for camera 2 for each checkerboard. See opencv stereoCalibrate documntation
    T1 = tv[0].T
    T2 = tv[1].T

    T_for_each_frame = T2 - R @ T1

    T = np.median(T_for_each_frame, 1)

    return T


def check_Rs(cal_data):
    CALIBRATION_FLAGS = cv2.CALIB_FIX_PRINCIPAL_POINT + cv2.CALIB_ZERO_TANGENT_DIST + cv2.CALIB_USE_INTRINSIC_GUESS
    stereo_imgpoints = cal_data['stereo_imgpoints']
    objpoints = cal_data['stereo_objpoints']

    pts_per_frame = np.shape(stereo_imgpoints)[2]
    num_frames = np.shape(stereo_imgpoints[0])[0]

    rv = []
    tv = []
    for i_cam in range(2):

        im_pts_un = []
        for i_frame in range(num_frames):

            im_pts_ud = cv2.undistortPoints(stereo_imgpoints[i_cam][i_frame], cal_data['mtx'][i_cam], cal_data['dist'][i_cam])
            un_pts = np.float32(cvb.unnormalize_points(im_pts_ud, cal_data['mtx'][i_cam]))
            im_pts_un.append(np.reshape(un_pts, (pts_per_frame, 1, 2)))
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints,
                                                       im_pts_un,
                                                       cal_data['im_size'][i_cam],
                                                       cal_data['mtx'][i_cam],
                                                       None,
                                                       flags=CALIBRATION_FLAGS)
        rv.append(np.squeeze(np.array(rvecs)))
        tv.append(np.squeeze(np.array(tvecs)))

    # R2est = []
    # R2_ffmest = []
    T_est = np.zeros((num_frames, 3))
    T_ffmest = np.zeros((num_frames, 3))
    for i_frame in range(num_frames):

        R1, _ = cv2.Rodrigues(np.squeeze(rv[0][i_frame]))
        R2, _ = cv2.Rodrigues(np.squeeze(rv[1][i_frame]))
        R2est = cal_data['R'] @ R1
        R2_ffmest = cal_data['R_ffm'] @ R1

        T1 = np.squeeze(tv[0][i_frame])
        T2 = np.squeeze(tv[1][i_frame])
        T2est = cal_data['R'] @ T1
        T2_ffmest = cal_data['R_ffm'] @ T1
        T = cal_data['T']

        T_est_frame = np.squeeze(T2) - cal_data['R'] @ T1
        T_ffmest_frame = np.squeeze(T2) - cal_data['R_ffm'] @ T1

        T_est[i_frame, :] = T_est_frame
        T_ffmest[i_frame, :] = T_ffmest_frame

        pass
    pass


def extract_valid_cbs_by_frame(calibration_data):

    cb_size = calibration_data['cb_size']
    vf = calibration_data['valid_frames']
    _, num_frames = np.shape(vf)

    views = [cvmd['view'] for cvmd in calibration_data['cropped_vid_metadata']]
    # Prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    cbrow = cb_size[0]
    cbcol = cb_size[1]
    objp = np.zeros((cbrow * cbcol, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cbcol, 0:cbrow].T.reshape(-1, 2)

    objpoints = []
    imgpoints = []

    frame_counter = 0

    # loop through all 3 views, find all valid images, translate them into the full image, perform the calibration
    num_validframes = [0, 0, 0]
    for i_frame in range(num_frames):
        for i_view, view in enumerate(views):
            if vf[i_view][i_frame]:
                imgpoints = np.array(calibration_data['cam_imgpoints'][i_view])
                cur_imgpoints = imgpoints[i_frame,:,:,:]
                crop_params = calibration_data['cropped_vid_metadata'][i_view]['crop_params']

                num_validframes[i_view] += 1

        # test to see if points match up on original image
        # vid_name = '/home/levlab/Public/rat_SR_videos_to_analyze/calibration_videos/calibration_videos_2021/calibration_videos_202107/calibration_videos_202107_box02/GridCalibration_box02_20210713_14-30-28.avi'
        # vid_obj = cv2.VideoCapture(vid_name)
        # vid_obj.set(cv2.CAP_PROP_POS_FRAMES, 134)
        # ret, cur_img = vid_obj.read()
        # corners = full_imgpoints[0,:,:,:]
        # corners_img = cv2.drawChessboardCorners(cur_img, cb_size, corners,
        #                                         True)
        # test_img = '/home/levlab/Public/rat_SR_videos_to_analyze/test_img.png'
        # cv2.imwrite(test_img, corners_img)
        # plt.imshow(corners_img)
        # plt.show()
        pass


def recalculate_E_and_F_from_stereo_matches(cal_data):

    mtx = cal_data['mtx']
    dist = cal_data['dist']
    stereo_im_pts = cal_data['stereo_imgpoints']

    cam_mtx = np.identity(3)
    stereo_unnorm = []
    stereo_ud = []
    pts_renormalized = []
    for i_cam in range(2):
        pts = np.array(stereo_im_pts[i_cam])
        pts_r = np.reshape(pts, (-1, 2))
        pts_ud = cv2.undistortPoints(pts_r, mtx[i_cam], dist[i_cam])
        pts_un = cvb.unnormalize_points(pts_ud, mtx[i_cam])
        stereo_unnorm.append(pts_un)
        stereo_ud.append(np.squeeze(pts_ud))
        pts_renormalized.append(cvb.normalize_points(pts_un, mtx[i_cam]))


    F_new, F_msk = cv2.findFundamentalMat(stereo_unnorm[0], stereo_unnorm[1], cv2.FM_RANSAC, 0.1, 0.999)
    E_new, E_msk = cv2.findEssentialMat(stereo_unnorm[0], stereo_unnorm[1], cal_data['mtx'][0], None,
                                         cal_data['mtx'][1], None, cv2.FM_RANSAC, 0.999, 1)

    F_from_E = np.linalg.inv(mtx[1].T) @ E_new @ np.linalg.inv(mtx[0])
    E_from_F = mtx[1].T @ F_new @ mtx[0]

    _, R_E, t_E, E_msk = cv2.recoverPose(E_new, stereo_unnorm[0], stereo_unnorm[1], np.identity(3))
    _, R_F, t_F, F_msk = cv2.recoverPose(E_from_F, stereo_unnorm[0], stereo_unnorm[1], np.identity(3))

    E = {
        'E_from_F': E_from_F,
        'E_new': E_new,
        'E_msk': E_msk,
         }
    F = {
        'F_from_E': F_from_E,
        'F_new': F_new,
        'F_msk': F_msk,
         }
    R = {
        'R_E': R_E,
        'R_F': R_F,
    }
    T = {
        't_E': t_E,
        't_F': t_F,
    }
    return E, F, R, T
