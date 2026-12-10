#!/usr/bin/env python3
"""RealChess Web: сайт для игры на настоящей доске. Камера телефона -> сервер на Python
(OpenCV + python-chess) -> Stockfish. Фигуры не распознаются: по изменению картинки
выбирается один из легальных ходов."""
import json
import os
import secrets
import shutil
import threading
import time
from functools import wraps
from pathlib import Path

import chess
import chess.engine
import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

BASE = Path(__file__).parent
SIZE = 800                # размер выпрямленной доски
SQ = SIZE // 8
MARGIN = int(SQ * 0.2)
MIN_ABS = 4.0             # минимальный порог "клетка изменилась"
MAX_ACTIVE = 6            # больше изменённых клеток -> рука/помеха в кадре
BOARD_CORNERS = np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])
PROMO_ORDER = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


# ---------------------------------------------------------------- Stockfish
_engine = None
_elock = threading.Lock()


def find_engine():
    for p in (os.environ.get("STOCKFISH_PATH"), str(BASE / "engine" / "stockfish"),
              shutil.which("stockfish"), "/usr/games/stockfish"):
        if p and Path(p).exists():
            return p
    raise RuntimeError("Stockfish не найден (задайте STOCKFISH_PATH)")


def engine_play(board, secs, elo):
    """Один общий процесс движка на всех; доска передаётся в каждом запросе."""
    global _engine
    with _elock:
        for _ in range(2):
            try:
                if _engine is None:
                    _engine = chess.engine.SimpleEngine.popen_uci(find_engine())
                    _engine.configure({"Threads": int(os.environ.get("THREADS", "1")),
                                       "Hash": int(os.environ.get("HASH", "64"))})
                opts = {"UCI_LimitStrength": bool(elo)}
                if elo:
                    opts["UCI_Elo"] = elo
                _engine.configure(opts)
                return _engine.play(board, chess.engine.Limit(time=secs),
                                    info=chess.engine.INFO_SCORE)
            except (chess.engine.EngineTerminatedError, BrokenPipeError):
                _engine = None
        raise RuntimeError("Движок не отвечает")


# ---------------------------------------------------------------- картинка
def prep(color):
    """Серый кадр с выравниванием освещения (деление на размытый фон)."""
    g = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(g, (0, 0), SQ * 0.8)
    return cv2.GaussianBlur(g / (bg + 1.0) * 128.0, (5, 5), 0)


class Tracker:
    """Следит за сдвигом камеры (ORB + гомография) и держит матрицу кадр->доска."""

    def __init__(self):
        self.orb = cv2.ORB_create(1500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.M = self.base_M = self.base_kp = self.base_des = None

    def set_base(self, img, M):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        quad = cv2.perspectiveTransform(BOARD_CORNERS.reshape(1, 4, 2), np.linalg.inv(M))
        mask = np.zeros_like(g)
        cv2.fillConvexPoly(mask, quad[0].astype(np.int32), 255)
        mask = cv2.dilate(mask, np.ones((61, 61), np.uint8))
        self.base_kp, self.base_des = self.orb.detectAndCompute(g, mask)
        self.base_M = self.M = M

    def rebase(self, img):
        self.set_base(img, self.M)

    def track(self, img):
        if self.base_des is None:
            return
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(g, None)
        if des is None:
            return
        matches = self.bf.match(self.base_des, des)
        if len(matches) < 25:
            return
        src = np.float32([self.base_kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if H is None or inl.sum() < 20 or not 0.5 < abs(np.linalg.det(H[:2, :2])) < 2.0:
            return
        self.M = self.base_M @ np.linalg.inv(H)


def sq_center(sq):
    return (int((chess.square_file(sq) + 0.5) * SQ),
            int((7 - chess.square_rank(sq) + 0.5) * SQ))


def sq_xy(M, sq):
    """Центр клетки в координатах кадра (для стрелки поверх видео)."""
    p = np.float32([[sq_center(sq)]])
    q = cv2.perspectiveTransform(p, np.linalg.inv(M))[0, 0]
    return [float(q[0]), float(q[1])]


def square_diffs(ref, new, sens):
    d = np.abs(ref - new)
    h = SQ // 2 - MARGIN
    vals = {}
    for sq in chess.SQUARES:
        cx, cy = sq_center(sq)
        vals[sq] = float(d[cy - h:cy + h, cx - h:cx + h].mean())
    arr = np.array(list(vals.values()))
    base = float(np.median(arr))
    sigma = 1.4826 * float(np.median(np.abs(arr - base)))
    thr = max(MIN_ABS, 6.0 * sigma) / sens
    return {s: max(0.0, v - base) for s, v in vals.items()}, thr


def affected(board, move):
    s = {move.from_square, move.to_square}
    if board.is_en_passant(move):
        s.add(chess.square(chess.square_file(move.to_square),
                           chess.square_rank(move.from_square)))
    if board.is_castling(move):
        r = chess.square_rank(move.from_square)
        s |= ({chess.square(7, r), chess.square(5, r)} if board.is_kingside_castling(move)
              else {chess.square(0, r), chess.square(3, r)})
    return s


def analyse(board, ref, new, sens=1.0):
    """-> (kind, groups): ok | ambiguous | occluded | none.
    Группа - ходы с одинаковыми from/to (варианты превращения)."""
    d, thr = square_diffs(ref, new, sens)
    active = [s for s, v in d.items() if v > thr]
    if len(active) > MAX_ACTIVE:
        return "occluded", []
    if not active:
        return "none", []
    total = sum(d.values())
    groups = {}
    for m in board.legal_moves:
        groups.setdefault((m.from_square, m.to_square), []).append(m)
    scored = []
    for ms in groups.values():
        inside = sum(d[s] for s in affected(board, ms[0]))
        scored.append((inside - (total - inside), ms))
    scored.sort(key=lambda x: -x[0])
    best, ms = scored[0]
    if best <= 0:
        return "none", []
    m0 = ms[0]
    ends_ok = d[m0.from_square] > thr and d[m0.to_square] > 0.4 * thr
    clear = len(scored) == 1 or scored[1][0] < 0.6 * best
    if ends_ok and clear:
        return "ok", [ms]
    return "ambiguous", [g for _, g in scored[:3]]


def key_of(m):
    return (m.from_square, m.to_square)


def rep_move(ms):
    return next((m for m in ms if m.promotion in (None, chess.QUEEN)), ms[0])


# ---------------------------------------------------------------- сессии
class Expired(Exception):
    pass


class Session:
    def __init__(self, color, elo, secs, sens):
        self.created = time.time()
        self.board = chess.Board()
        self.human = chess.WHITE if color == "white" else chess.BLACK
        self.elo, self.secs, self.sens = elo, secs, sens
        self.tracker = Tracker()
        self.ref = None
        self.hint = self.hint_board = None   # ход движка, который надо сделать руками
        self.pending = None                  # ожидается выбор пользователя
        self.last_img = None
        self.eval = ""


SESS = {}
SLOCK = threading.Lock()


def sess():
    s = SESS.get(request.form.get("sid", ""))
    if not s:
        raise Expired()
    return s


def api(fn):
    @wraps(fn)
    def w(*a, **k):
        try:
            return fn(*a, **k)
        except Expired:
            return jsonify(status="expired", msg="Сессия устарела, начните заново."), 404
        except Exception as e:  # noqa: BLE001
            app.logger.exception("api error")
            return jsonify(status="error", msg=f"Ошибка сервера: {e}"), 500
    return w


def decode(name="frame"):
    f = request.files.get(name)
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR) if f else None
    if img is None:
        raise ValueError("кадр не получен")
    return img


def snapshot(s, status, msg, **extra):
    phys = s.hint_board if s.hint else s.board   # позиция, которая сейчас на доске
    d = dict(status=status, msg=msg, fen=phys.board_fen(), eval=s.eval,
             pgn=chess.Board().variation_san(s.board.move_stack) if s.board.move_stack else "")
    if s.hint:
        d["hint"] = dict(san=s.hint_board.san(s.hint),
                         frm=chess.square_name(s.hint.from_square),
                         to=chess.square_name(s.hint.to_square),
                         from_xy=sq_xy(s.tracker.M, s.hint.from_square),
                         to_xy=sq_xy(s.tracker.M, s.hint.to_square))
    d.update(extra)
    return jsonify(d)


def engine_reply(s):
    s.hint_board = s.board.copy()
    res = engine_play(s.board, s.secs, s.elo)
    s.hint = res.move
    score = res.info.get("score")
    if score is not None:
        w = score.white()
        s.eval = (f"мат в {abs(w.mate())}" + (" (белые)" if w.mate() > 0 else " (чёрные)")
                  if w.is_mate() else f"{w.score() / 100:+.2f}")
    s.board.push(s.hint)


def finish(s, msg):
    """После принятого хода: конец партии / ответ движка / ход игрока."""
    if s.board.is_game_over() and s.hint is None:
        o = s.board.outcome()
        return snapshot(s, "over", f"{msg} Партия окончена: {s.board.result()} "
                                   f"({o.termination.name}).")
    if s.hint is None and s.board.turn != s.human:
        engine_reply(s)
    if s.hint:
        h = s.hint_board.san(s.hint)
        return snapshot(s, "ok", f"{msg} Сделайте ход движка: {h} "
                                 f"({chess.square_name(s.hint.from_square)} → "
                                 f"{chess.square_name(s.hint.to_square)}).")
    return snapshot(s, "ok", f"{msg} Ваш ход.")


def commit(s, move, gray):
    san = s.board.san(move)
    s.board.push(move)
    s.ref = gray
    s.tracker.rebase(s.last_img)
    return finish(s, f"Принят ваш ход: {san}.")


def promo_choice(s, moves, gray):
    moves = sorted(moves, key=lambda m: PROMO_ORDER.index(m.promotion))
    s.pending = dict(kind="promo", moves=moves, gray=gray)
    return snapshot(s, "choose", "Во что превратилась пешка?",
                    choices=[s.board.san(m) for m in moves])


# ---------------------------------------------------------------- API
@app.route("/")
def index():
    return send_from_directory(BASE / "static", "index.html")


@app.post("/api/start")
@api
def start():
    f = request.form
    elo = int(f["elo"]) if f.get("elo", "").isdigit() else 0
    elo = min(3190, max(1320, elo)) if elo else 0
    secs = min(5.0, max(0.1, float(f.get("secs", 1.0))))
    sens = min(4.0, max(0.3, float(f.get("sens", 1.0))))
    with SLOCK:
        for k in [k for k, v in SESS.items() if time.time() - v.created > 3 * 3600]:
            del SESS[k]
        if len(SESS) > 100:
            return jsonify(status="error", msg="Сервер занят, попробуйте позже."), 503
        sid = secrets.token_urlsafe(16)
        SESS[sid] = Session(f.get("color", "white"), elo, secs, sens)
    return jsonify(status="ok", sid=sid)


@app.post("/api/calibrate")
@api
def calibrate():
    s = sess()
    img = decode()
    pts = np.float32(json.loads(request.form["corners"]))   # a8, h8, h1, a1
    if pts.shape != (4, 2):
        raise ValueError("нужно 4 угла")
    M = cv2.getPerspectiveTransform(pts, BOARD_CORNERS)
    if not np.isfinite(M).all():
        raise ValueError("не удалось посчитать перспективу")
    s.tracker.set_base(img, M)
    s.last_img = img
    s.ref = prep(cv2.warpPerspective(img, M, (SIZE, SIZE)))
    s.board, s.hint, s.hint_board, s.pending, s.eval = chess.Board(), None, None, None, ""
    return finish(s, "Калибровка готова. Играем.")


@app.post("/api/check")
@api
def check():
    s = sess()
    if s.ref is None:
        raise ValueError("сначала калибровка")
    img = decode()
    s.tracker.track(img)
    s.last_img = img
    gray = prep(cv2.warpPerspective(img, s.tracker.M, (SIZE, SIZE)))
    s.pending = None
    basis = s.hint_board if s.hint else s.board
    kind, groups = analyse(basis, s.ref, gray, s.sens)

    if s.hint:  # проверяем, что на доске сделан именно ход движка
        if kind in ("ok", "ambiguous") and key_of(groups[0][0]) == key_of(s.hint):
            s.ref, s.hint, s.hint_board = gray, None, None
            s.tracker.rebase(img)
            return finish(s, "Ход движка принят.")
        if kind == "occluded":
            return snapshot(s, "occluded", "В кадре рука или помеха. Уберите руку и повторите.")
        return snapshot(s, "mismatch", "Не совпало с ходом движка. Проверьте доску и повторите.")

    if kind == "ok":
        if len(groups[0]) > 1:
            return promo_choice(s, groups[0], gray)
        return commit(s, groups[0][0], gray)
    if kind == "ambiguous":
        s.pending = dict(kind="ambig", groups=groups, gray=gray)
        return snapshot(s, "choose", "Не уверен в ходе. Какой вы сделали?",
                        choices=[s.board.san(rep_move(g)) for g in groups])
    if kind == "occluded":
        return snapshot(s, "occluded", "В кадре рука или помеха. Уберите руку и повторите.")
    return snapshot(s, "none", "Ход не распознан. Проверьте доску и свет, повторите.")


@app.post("/api/choose")
@api
def choose():
    s = sess()
    p, s.pending = s.pending, None
    idx = int(request.form.get("idx", -1))
    if not p or idx < 0:
        return snapshot(s, "none", "Отменено. Поправьте фигуры и повторите.")
    if p["kind"] == "ambig":
        g = p["groups"][idx]
        return promo_choice(s, g, p["gray"]) if len(g) > 1 else commit(s, g[0], p["gray"])
    return commit(s, p["moves"][idx], p["gray"])


if __name__ == "__main__":
    # HTTPS=1 -> самоподписанный сертификат (нужен pip install cryptography),
    # браузеру телефона нужен HTTPS для доступа к камере.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)),
            ssl_context="adhoc" if os.environ.get("HTTPS") else None)
