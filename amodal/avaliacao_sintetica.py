"""
Avaliação quantitativa com oclusão sintética (verdade amodal exata).

1. Verdade: máscara completa da peça (quadro sem oclusão) com rotação, escala e
   translação aleatórias -> G.
2. Oclusor: máscara REAL da mão, retirada de um quadro ocluído do vídeo e colocada
   na mesma posição relativa à peça -> H.
3. Máscara visível simulada: V = G − H (o que o SeC veria).
4. Comparação de quatro métodos que estimam a máscara completa a partir de V.
"""
import argparse, os, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from completamento_amodal import mascara_mesa, mascara_mao, transformar, alinhar, janela, iou

METODOS = ["SeC (somente visível)", "Fecho convexo", "Memória sem alinhamento", "Proposto (memória + alinhamento)"]


def main():
    ap = argparse.ArgumentParser(description="Avaliação com oclusão sintética usando mãos reais")
    ap.add_argument("--quadros", required=True)
    ap.add_argument("--mascaras", required=True)
    ap.add_argument("--amodal", required=True, help="pasta amodal/ gerada por completamento_amodal.py")
    ap.add_argument("--ref", type=int, default=0, help="quadro sem oclusão usado como verdade")
    ap.add_argument("--n", type=int, default=400, help="número de ensaios")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--semente", type=int, default=0)
    a = ap.parse_args(); rng = np.random.default_rng(a.semente)

    G0 = cv2.imread(os.path.join(a.mascaras, f"{a.ref:05d}.png"), 0) > 0
    ys, xs = np.nonzero(G0); c0 = (float(xs.mean()), float(ys.mean()))
    img0 = cv2.imread(os.path.join(a.quadros, f"{a.ref:05d}.jpg")); mesa = mascara_mesa(img0)
    area_ref = G0.sum()

    # quadros com oclusão real: fonte das máscaras de mão
    candidatos = []
    for n in sorted(os.listdir(a.mascaras)):
        V = cv2.imread(os.path.join(a.mascaras, n), 0) > 0
        if V.sum() < 0.9 * area_ref:
            candidatos.append(int(n[:-4]))

    linhas = []
    for t in range(a.n):
        k = int(rng.choice(candidatos))
        img = cv2.imread(os.path.join(a.quadros, f"{k:05d}.jpg"))
        Hk = mascara_mao(img, mesa)
        Ak = cv2.imread(os.path.join(a.amodal, f"{k:05d}.png"), 0) > 0
        yk, xk = np.nonzero(Ak); ck = (xk.mean(), yk.mean())
        # pose verdadeira da peça e pose "anterior" (como se viesse do quadro anterior)
        verdade = [rng.uniform(-30, 30), rng.uniform(0.9, 1.1), rng.uniform(-15, 15), rng.uniform(-15, 15)]
        G = transformar(G0, c0, verdade, G0.shape)
        yg, xg = np.nonzero(G); cg = (xg.mean(), yg.mean())
        M = np.float32([[1, 0, cg[0] - ck[0]], [0, 1, cg[1] - ck[1]]])
        H = cv2.warpAffine(Hk.astype(np.uint8), M, (G.shape[1], G.shape[0]), flags=cv2.INTER_NEAREST) > 0
        V = G & ~H
        ocl = 1 - V.sum() / G.sum()
        if V.sum() < 50 or ocl < 0.05:
            continue
        anterior = [verdade[0] + rng.normal(0, 4), verdade[1] * (1 + rng.normal(0, 0.03)),
                    verdade[2] + rng.normal(0, 4), verdade[3] + rng.normal(0, 4)]
        zona = cv2.dilate(H.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        previsoes = {}
        previsoes[METODOS[0]] = V
        fecho = np.zeros(V.shape, np.uint8)
        cnt, _ = cv2.findContours(V.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillPoly(fecho, [cv2.convexHull(np.vstack(cnt))], 1)
        previsoes[METODOS[1]] = fecho > 0
        Tp = transformar(G0, c0, anterior, G0.shape)
        previsoes[METODOS[2]] = V | (Tp & zona)
        roi = janela(G0 | V, 90, V.shape)
        pose, _ = alinhar(G0, c0, V, H, anterior, roi)
        Ta = transformar(G0, c0, pose, G0.shape)
        previsoes[METODOS[3]] = cv2.morphologyEx((V | (Ta & zona)).astype(np.uint8), cv2.MORPH_CLOSE,
                                                 np.ones((5, 5), np.uint8)) > 0
        oculta = G & ~V
        for nome, P in previsoes.items():
            linhas.append({"ensaio": t, "mao_do_quadro": k, "oclusao": ocl, "metodo": nome,
                           "iou_amodal": iou(P, G), "iou_regiao_oculta": iou(P & ~V, oculta)})

    df = pd.DataFrame(linhas); os.makedirs(a.saida, exist_ok=True)
    df.to_csv(os.path.join(a.saida, "resultados_sinteticos.csv"), index=False)
    df["nivel"] = pd.cut(df.oclusao, [0, .3, .5, 1], labels=["<30%", "30-50%", ">50%"])
    glob_ = df.groupby("metodo", sort=False)[["iou_amodal", "iou_regiao_oculta"]].mean()
    por_nivel = df.pivot_table(index="metodo", columns="nivel", values="iou_amodal", aggfunc="mean", observed=False)
    print(glob_.round(3)); print(por_nivel.round(3))
    glob_.to_csv(os.path.join(a.saida, "tabela_global.csv"))
    por_nivel.to_csv(os.path.join(a.saida, "tabela_por_nivel.csv"))


if __name__ == "__main__":
    main()
