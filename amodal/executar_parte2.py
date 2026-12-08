"""
Executa o método proposto sobre um clipe já processado pelo SeC (não requer GPU):
  1) extrai os quadros do vídeo, se necessário (a partir de metricas.json do clipe);
  2) completamento amodal                      -> saida_amodal/
  3) avaliação com oclusão sintética           -> avaliacao/
  4) resumo e figura de resultados             -> resumo_parte2.json, figura_amodal_<clipe>.png

Uso:
  python executar_parte2.py --clipe resultados_sec/camara_1_frontal_3s --video camara_1_frontal.avi
"""
import argparse, json, os, subprocess, sys
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))


def pasta(clipe, *nomes):
    """Aceita os nomes atuais (quadros/, mascaras/) e os de versões anteriores (frames/, masks/)."""
    for n in nomes:
        p = os.path.join(clipe, n)
        if os.path.isdir(p):
            return p
    return os.path.join(clipe, nomes[0])


def main():
    ap = argparse.ArgumentParser(description="Método proposto: completamento, avaliação e figura")
    ap.add_argument("--clipe", required=True, help="pasta do clipe (com mascaras/ e metricas.json)")
    ap.add_argument("--video", default=None, help="vídeo original (padrão: o indicado em metricas.json)")
    ap.add_argument("--n", type=int, default=400, help="ensaios da avaliação sintética")
    a = ap.parse_args()
    clipe = a.clipe.rstrip("/"); nome = os.path.basename(clipe)
    met = json.load(open(os.path.join(clipe, "metricas.json")))
    video = a.video or met["video"]
    quadros = pasta(clipe, "quadros", "frames")
    mascaras = pasta(clipe, "mascaras", "masks")
    n_masc = len([f for f in os.listdir(mascaras) if f.endswith(".png")])

    # 1) quadros
    if not os.path.isdir(quadros) or len(os.listdir(quadros)) < n_masc:
        os.makedirs(quadros, exist_ok=True)
        print(f"[1/4] Extraindo quadros de {video} a partir de {met['inicio_s']} s")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(met["inicio_s"]), "-i", video,
                        "-frames:v", str(n_masc), "-q:v", "2", "-start_number", "0",
                        os.path.join(quadros, "%05d.jpg")], check=True)
    else:
        print("[1/4] Quadros já disponíveis")

    # 2) completamento amodal
    print("[2/4] Completamento amodal")
    saida = os.path.join(clipe, "saida_amodal")
    subprocess.run([sys.executable, os.path.join(AQUI, "completamento_amodal.py"),
                    "--quadros", quadros, "--mascaras", mascaras, "--saida", saida], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", os.path.join(saida, "comparacao.mp4"),
                    "-vcodec", "libx264", "-pix_fmt", "yuv420p", os.path.join(saida, "comparacao_h264.mp4")], check=True)

    # 3) avaliação sintética (o quadro 0 do clipe deve mostrar a peça inteira)
    print("[3/4] Avaliação com oclusão sintética")
    subprocess.run([sys.executable, os.path.join(AQUI, "avaliacao_sintetica.py"),
                    "--quadros", quadros, "--mascaras", mascaras, "--amodal", os.path.join(saida, "amodal"),
                    "--saida", os.path.join(clipe, "avaliacao"), "--n", str(a.n)], check=True)

    # 4) resumo e figura
    print("[4/4] Resumo e figura")
    resumo_e_figura(clipe, quadros, mascaras, saida)


def resumo_e_figura(clipe, quadros, mascaras, saida):
    nome = os.path.basename(clipe.rstrip("/"))
    d = pd.read_csv(os.path.join(saida, "areas_amodal.csv"))
    ref = d.area_sec[:20].median()
    occ = d[d.area_sec < 0.9 * ref]
    resumo = {"clipe": nome, "area_referencia_px": float(ref), "quadros_com_oclusao": int(len(occ))}
    if len(occ):
        resumo.update({
            "SeC_area_relativa_media": round(float((occ.area_sec / ref).mean()), 3),
            "SeC_area_relativa_min": round(float((occ.area_sec / ref).min()), 3),
            "Proposto_area_relativa_media": round(float((occ.area_amodal / ref).mean()), 3),
            "Proposto_area_relativa_min": round(float((occ.area_amodal / ref).min()), 3),
            "Proposto_area_relativa_max": round(float((occ.area_amodal / ref).max()), 3)})
        escolhidos = list(occ.sort_values("area_sec").frame.iloc[np.linspace(0, len(occ) - 1, 4).astype(int)])
        escolhidos = sorted(set(int(x) for x in escolhidos))
    else:
        escolhidos = [int(x) for x in np.linspace(0, len(d) - 1, 4)]
    json.dump(resumo, open(os.path.join(clipe, "resumo_parte2.json"), "w"), indent=2, ensure_ascii=False)

    A0 = cv2.imread(os.path.join(saida, "amodal", f"{escolhidos[0]:05d}.png"), 0) > 0
    ys, xs = np.nonzero(A0); cy, cx = int(ys.mean()), int(xs.mean())
    img0 = cv2.imread(os.path.join(quadros, f"{escolhidos[0]:05d}.jpg")); H, W = img0.shape[:2]
    y0, x0 = max(0, min(cy - 150, H - 300)), max(0, min(cx - 160, W - 320))
    fig = plt.figure(figsize=(3 * len(escolhidos) + 1, 7))
    for j, n in enumerate(escolhidos):
        im = cv2.imread(os.path.join(quadros, f"{n:05d}.jpg"))[y0:y0 + 300, x0:x0 + 320].copy()
        V = cv2.imread(os.path.join(mascaras, f"{n:05d}.png"), 0)[y0:y0 + 300, x0:x0 + 320] > 0
        A = cv2.imread(os.path.join(saida, "amodal", f"{n:05d}.png"), 0)[y0:y0 + 300, x0:x0 + 320] > 0
        for lin, (m, cor) in enumerate([(V, (48, 114, 244)), (A, (224, 125, 37))]):
            v = im.copy(); camada = np.zeros_like(v); camada[m] = cor; v = cv2.addWeighted(v, 1, camada, .5, 0)
            if lin == 1:
                ex = A & ~V; v[ex] = (0.4 * v[ex] + 0.6 * np.array((71, 70, 236))).astype(np.uint8)
            cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(v, cnt, -1, cor, 2)
            ax = fig.add_subplot(3, len(escolhidos), lin * len(escolhidos) + j + 1)
            ax.imshow(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)); ax.axis("off")
            ax.set_title(f'{"SeC" if lin == 0 else "Proposto"}, quadro {n}', fontsize=9)
    ax = fig.add_subplot(3, 1, 3)
    ax.plot(d.frame, d.area_sec, color="#f47230", lw=2, label="SeC (somente visível)")
    ax.plot(d.frame, d.area_amodal, color="#257de0", lw=2, label="SeC + completamento amodal (proposto)")
    ax.axhline(ref, ls=":", color="gray", label="Área da peça inteira")
    ax.set_xlabel("quadro do clipe"); ax.set_ylabel("área (px)"); ax.set_ylim(0, ref * 1.6)
    ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"{nome}: em vermelho, a região reconstruída sob a mão", fontsize=11)
    plt.tight_layout(); caminho = os.path.join(clipe, f"figura_amodal_{nome}.png"); plt.savefig(caminho, dpi=200)
    print("[ok] Resumo:", json.dumps(resumo, ensure_ascii=False))
    print("[ok] Figura:", caminho)


if __name__ == "__main__":
    main()
