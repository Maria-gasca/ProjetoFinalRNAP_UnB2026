"""
Completamento amodal das máscaras do SeC com memória temporal de forma.

Ideia:
  1. Enquanto a peça aparece inteira (a mão não a toca), a sua máscara é guardada
     como modelo de forma.
  2. Quando a mão cobre a peça, procura-se a rotação, a escala e a translação do
     modelo que melhor explicam a parte visível:
         (modelo transformado − mão) ≈ máscara do SeC.
  3. Máscara amodal = máscara visível do SeC ∪ (modelo alinhado ∩ região da mão).

Entrada: pasta de quadros (JPG) e pasta de máscaras do SeC (PNG).
Não requer GPU.
"""
import argparse, csv, os
import cv2
import numpy as np


# ------------------------------------------------------------------ mão e mesa
def mascara_mesa(img):
    """Região da mesa preta: fecho convexo da maior região escura do quadro."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    escuro = (g < 70).astype(np.uint8)
    escuro = cv2.morphologyEx(escuro, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, rot, est, _ = cv2.connectedComponentsWithStats(escuro)
    k = 1 + np.argmax(est[1:, cv2.CC_STAT_AREA])
    cnt, _ = cv2.findContours((rot == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fecho = cv2.convexHull(max(cnt, key=cv2.contourArea))
    m = np.zeros_like(escuro); cv2.fillConvexPoly(m, fecho, 1)
    return m.astype(bool)


def mascara_mao(img, mesa):
    """Pele por cor no espaço YCrCb, restrita à mesa para ignorar o tampo de madeira."""
    y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    h = cv2.inRange(y, (40, 138, 77), (255, 180, 127))
    h = cv2.morphologyEx(h, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    h = cv2.morphologyEx(h, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return (h > 0) & mesa


# ------------------------------------------------------------------ geometria
def transformar(modelo, centro, pose, shape):
    """Aplica a pose (theta em graus, escala, tx, ty) ao modelo, girando em torno do centro."""
    th, s, tx, ty = pose
    M = cv2.getRotationMatrix2D(centro, th, s)
    M[0, 2] += tx; M[1, 2] += ty
    return cv2.warpAffine(modelo.astype(np.uint8), M, (shape[1], shape[0]),
                          flags=cv2.INTER_NEAREST) > 0


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / u if u else 1.0


def alinhar(modelo, centro, visivel, mao, pose0, roi, lam=0.2):
    """Busca local por coordenadas da pose que maximiza IoU(modelo' − mão, visível) − lam·|ln s|."""
    y0, y1, x0, x1 = roi
    V, H = visivel[y0:y1, x0:x1], mao[y0:y1, x0:x1]
    T = modelo[y0:y1, x0:x1]
    c = (centro[0] - x0, centro[1] - y0)

    def custo(p):
        Tp = transformar(T, c, p, T.shape)
        return iou(Tp & ~H, V) - lam * abs(np.log(p[1]))

    pose, melhor = list(pose0), custo(pose0)
    passos = [4.0, 0.04, 4.0, 4.0]                       # graus, escala, px, px
    limites = [(-60, 60), (0.8, 1.25), (-80, 80), (-80, 80)]
    for _ in range(6):
        melhorou = True
        while melhorou:
            melhorou = False
            for i in range(4):
                for sinal in (-1, 1):
                    p = list(pose); p[i] = float(np.clip(p[i] + sinal * passos[i], *limites[i]))
                    v = custo(p)
                    if v > melhor + 1e-4:
                        pose, melhor, melhorou = p, v, True
        passos = [x / 2 for x in passos]
    return pose, melhor


def janela(m, margem, shape):
    ys, xs = np.nonzero(m)
    return (max(ys.min() - margem, 0), min(ys.max() + margem, shape[0]),
            max(xs.min() - margem, 0), min(xs.max() + margem, shape[1]))


def ocluida(visivel, mao, px=6, limiar=0.03):
    """A peça está ocluída quando mais de 3% do anel de 6 px em volta da máscara é mão."""
    anel = cv2.dilate(visivel.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0
    anel &= ~visivel
    return (anel & mao).sum() / max(anel.sum(), 1) > limiar


# ------------------------------------------------------------------ método
class CompletadorAmodal:
    def __init__(self):
        self.modelo = None; self.centro = None; self.pose = [0.0, 1.0, 0.0, 0.0]

    def atualizar_modelo(self, m):
        self.modelo = m.copy()
        ys, xs = np.nonzero(m)
        self.centro = (float(xs.mean()), float(ys.mean()))
        self.pose = [0.0, 1.0, 0.0, 0.0]

    def passo(self, visivel, mao):
        info = {"ocluida": False, "ajuste": None}
        if self.modelo is None or not ocluida(visivel, mao):
            if visivel.sum() > 0:
                self.atualizar_modelo(visivel)
            return visivel.copy(), info
        info["ocluida"] = True
        if visivel.sum() == 0:                           # totalmente oculta: mantém a última pose
            return transformar(self.modelo, self.centro, self.pose, visivel.shape), info
        roi = janela(self.modelo | visivel, 90, visivel.shape)
        self.pose, info["ajuste"] = alinhar(self.modelo, self.centro, visivel, mao, self.pose, roi)
        Tp = transformar(self.modelo, self.centro, self.pose, visivel.shape)
        zona_mao = cv2.dilate(mao.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        amodal = visivel | (Tp & zona_mao)
        amodal = cv2.morphologyEx(amodal.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        return amodal, info


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Completamento amodal sobre as máscaras do SeC")
    ap.add_argument("--quadros", required=True, help="pasta com os quadros do clipe (00000.jpg, ...)")
    ap.add_argument("--mascaras", required=True, help="pasta com as máscaras do SeC (00000.png, ...)")
    ap.add_argument("--saida", required=True, help="pasta de saída")
    ap.add_argument("--fps", type=float, default=30)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.saida, "amodal"), exist_ok=True)
    nomes = sorted(f for f in os.listdir(a.mascaras) if f.endswith(".png"))
    img0 = cv2.imread(os.path.join(a.quadros, nomes[0].replace(".png", ".jpg")))
    mesa = mascara_mesa(img0)
    comp = CompletadorAmodal()
    h, w = img0.shape[:2]
    vw = cv2.VideoWriter(os.path.join(a.saida, "comparacao.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (2 * w, h))
    linhas = []
    for n in nomes:
        i = int(n[:-4])
        img = cv2.imread(os.path.join(a.quadros, n.replace(".png", ".jpg")))
        V = cv2.imread(os.path.join(a.mascaras, n), 0) > 0
        H = mascara_mao(img, mesa)
        A, info = comp.passo(V, H)
        cv2.imwrite(os.path.join(a.saida, "amodal", n), A.astype(np.uint8) * 255)
        linhas.append({"frame": i, "area_sec": int(V.sum()), "area_amodal": int(A.sum()),
                       "ocluida": info["ocluida"], "ajuste": info["ajuste"]})
        esq, dir_ = img.copy(), img.copy()
        for vis, m, cor, txt in ((esq, V, (48, 114, 244), "SeC (visivel)"),
                                 (dir_, A, (224, 125, 37), "SeC + completamento amodal")):
            camada = np.zeros_like(vis); camada[m] = cor
            vis[:] = cv2.addWeighted(vis, 1, camada, 0.5, 0)
            cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnt, -1, cor, 2)
            cv2.putText(vis, f"{txt}  quadro {i}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        vw.write(np.hstack([esq, dir_]))
    vw.release()
    with open(os.path.join(a.saida, "areas_amodal.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=linhas[0].keys()); wr.writeheader(); wr.writerows(linhas)
    print(f"[ok] {len(linhas)} quadros, {sum(r['ocluida'] for r in linhas)} com oclusão -> {a.saida}")


if __name__ == "__main__":
    main()
