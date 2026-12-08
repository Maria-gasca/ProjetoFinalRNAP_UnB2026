"""
Executa o SeC (ICLR 2026) sobre um clipe de um vídeo da bancada de montagem.
Baseado em demo.ipynb de https://github.com/OpenIXCLab/SeC.
Configurado para GPUs de 16 GB (Tesla T4 no Google Colab): clipes curtos, quadros e
estado do SAM 2 mantidos na memória da CPU e banco de memória reduzido (--maskmem).

Uso (a partir da pasta SeC/ do repositório oficial):
  # 1) Primeiro quadro do clipe com grade de coordenadas, para localizar a peça
  python executar_sec.py --video camara_1_frontal.avi --inicio 3 --duracao 10
  # 2) Segmentação da peça a partir de uma caixa (x_min,y_min,x_max,y_max) ou de cliques (x,y)
  python executar_sec.py --video camara_1_frontal.avi --inicio 3 --duracao 10 --box 389,188,453,271 --maskmem 10
  python executar_sec.py --video camara_1_frontal.avi --inicio 3 --duracao 10 --points 420,229 --maskmem 10

Saídas em --saida (padrão: ./resultados_sec/<vídeo>_<início>s/):
  quadros/  mascaras/  sobreposicao.mp4  areas.csv  metricas.json
"""
import argparse, json, os, subprocess, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import cv2
import numpy as np
import torch


def extrair_quadros(video, pasta, inicio, duracao):
    os.makedirs(pasta, exist_ok=True)
    if any(f.endswith(".jpg") for f in os.listdir(pasta)):
        print(f"[info] Quadros já extraídos em {pasta}")
        return
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(inicio), "-i", video,
           "-t", str(duracao), "-q:v", "2", "-start_number", "0", os.path.join(pasta, "%05d.jpg")]
    subprocess.run(cmd, check=True)


def listar_quadros(pasta):
    n = [p for p in os.listdir(pasta) if p.lower().endswith((".jpg", ".jpeg"))]
    n.sort(key=lambda p: int(os.path.splitext(p)[0]))
    return n


def salvar_grade(caminho_img, saida, passo=40):
    img = cv2.imread(caminho_img)
    h, w = img.shape[:2]
    for x in range(0, w, passo):
        cv2.line(img, (x, 0), (x, h), (0, 255, 255), 1)
        if x % (passo * 2) == 0:
            cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    for y in range(0, h, passo):
        cv2.line(img, (0, y), (w, y), (0, 255, 255), 1)
        if y % (passo * 2) == 0:
            cv2.putText(img, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    cv2.imwrite(saida, img)


def main():
    ap = argparse.ArgumentParser(description="SeC sobre um clipe de vídeo em GPU de 16 GB")
    ap.add_argument("--video", required=True, help="vídeo de entrada (.avi ou .mp4)")
    ap.add_argument("--inicio", type=float, default=0, help="segundo em que o clipe começa")
    ap.add_argument("--duracao", type=float, default=10, help="duração do clipe em segundos")
    ap.add_argument("--modelo", default="saved_models/SeC-4B", help="pasta do checkpoint SeC-4B")
    ap.add_argument("--saida", default=None)
    ap.add_argument("--quadro", type=int, default=0, help="quadro do clipe em que a peça é indicada (sem oclusão)")
    ap.add_argument("--points", nargs="*", default=None, help="cliques positivos 'x,y'")
    ap.add_argument("--box", default=None, help="caixa 'x_min,y_min,x_max,y_max'")
    ap.add_argument("--maskmem", type=int, default=None, help="quadros no banco de memória do SAM 2 (original: 22; na T4: 10)")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--flash_attn", action="store_true", help="somente GPUs Ampere ou mais novas com flash-attn instalado")
    ap.add_argument("--sem_low_mem", action="store_true", help="desativa a carga do modelo por partes")
    args = ap.parse_args()

    base = os.path.splitext(os.path.basename(args.video))[0]
    saida = args.saida or os.path.join("resultados_sec", f"{base}_{int(args.inicio)}s")
    pasta_quadros = os.path.join(saida, "quadros")
    extrair_quadros(args.video, pasta_quadros, args.inicio, args.duracao)
    quadros = listar_quadros(pasta_quadros)
    print(f"[info] Clipe: {len(quadros)} quadros")

    if not args.points and not args.box:
        caminho = os.path.join(saida, f"grade_quadro{args.quadro}.jpg")
        salvar_grade(os.path.join(pasta_quadros, quadros[args.quadro]), caminho)
        print(f"[info] Grade de coordenadas salva em {caminho}")
        return

    from inference.configuration_sec import SeCConfig
    from inference.modeling_sec import SeCModel
    from transformers import AutoTokenizer

    # A T4 não tem suporte nativo a bf16; o PyTorch emula a operação (mais lento).
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    t0 = time.perf_counter()
    config = SeCConfig.from_pretrained(args.modelo)
    config.hydra_overrides_extra = ["++model.non_overlap_masks=false"]
    carga = dict(config=config, torch_dtype=torch.bfloat16, use_flash_attn=args.flash_attn)
    if not args.sem_low_mem:
        # carga dos pesos por partes diretamente na GPU (evita esgotar a RAM do Colab)
        carga.update(low_cpu_mem_usage=True, device_map={"": 0})
    model = SeCModel.from_pretrained(args.modelo, **carga).eval()
    if args.sem_low_mem:
        model = model.to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.modelo, trust_remote_code=True)
    ge = model.grounding_encoder
    print(f"[info] Banco de memória original do SeC: {ge.num_maskmem} quadros")
    if args.maskmem and args.maskmem < ge.num_maskmem:
        # mantém as codificações temporais dos quadros mais recentes e a do quadro de referência
        enc = ge.maskmem_tpos_enc.data
        ge.maskmem_tpos_enc = torch.nn.Parameter(torch.cat([enc[:args.maskmem - 1], enc[-1:]], 0), requires_grad=False)
        ge.num_maskmem = args.maskmem
        print(f"[info] Banco de memória reduzido para {args.maskmem} quadros")
    t_carga = time.perf_counter() - t0
    print(f"[info] Modelo carregado em {t_carga:.0f} s | VRAM {torch.cuda.memory_allocated()/1e9:.1f} GB")

    estado = ge.init_state(video_path=pasta_quadros, offload_video_to_cpu=True, offload_state_to_cpu=True)
    ge.reset_state(estado)

    kw = dict(inference_state=estado, frame_idx=args.quadro, obj_id=1)
    if args.box:
        kw["box"] = np.array([float(v) for v in args.box.split(",")], dtype=np.float32)
    else:
        pts = np.array([[float(v) for v in p.split(",")] for p in args.points], dtype=np.float32)
        kw["points"], kw["labels"] = pts, np.ones(len(pts), dtype=np.int32)
    _, _, logits = ge.add_new_points_or_box(**kw)
    mascara_ini = (logits[0] > 0.0).cpu().numpy()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    resultados = {}
    for idx, _, logits in model.propagate_in_video(
            estado, start_frame_idx=args.quadro, reverse=False,
            init_mask=mascara_ini, tokenizer=tokenizer):
        resultados[idx] = (logits[0] > 0.0).cpu().numpy().squeeze()
    t_prop = time.perf_counter() - t0
    vram_pico = torch.cuda.max_memory_allocated() / 1e9

    pasta_masc = os.path.join(saida, "mascaras")
    os.makedirs(pasta_masc, exist_ok=True)
    h, w = cv2.imread(os.path.join(pasta_quadros, quadros[0])).shape[:2]
    writer = cv2.VideoWriter(os.path.join(saida, "sobreposicao.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    with open(os.path.join(saida, "areas.csv"), "w") as f:
        f.write("frame,area_px\n")
        for i, nq in enumerate(quadros):
            img = cv2.imread(os.path.join(pasta_quadros, nq))
            m = resultados.get(i)
            if m is not None:
                m = m.astype(np.uint8)
                cv2.imwrite(os.path.join(pasta_masc, f"{i:05d}.png"), m * 255)
                cor = np.zeros_like(img); cor[m > 0] = (48, 114, 244)
                img = cv2.addWeighted(img, 1.0, cor, 0.5, 0)
                cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cont, -1, (48, 114, 244), 2)
                f.write(f"{i},{int(m.sum())}\n")
            cv2.putText(img, f"quadro {i}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(img)
    writer.release()

    met = {"video": args.video, "inicio_s": args.inicio, "quadros": len(quadros),
           "gpu": torch.cuda.get_device_name(0), "carga_modelo_s": round(t_carga, 1),
           "propagacao_s": round(t_prop, 1), "quadros_por_segundo": round(len(resultados) / t_prop, 2),
           "vram_pico_gb": round(vram_pico, 2), "maskmem": ge.num_maskmem,
           "prompt": {"points": args.points, "box": args.box}}
    json.dump(met, open(os.path.join(saida, "metricas.json"), "w"), indent=2, ensure_ascii=False)
    print("[ok]", json.dumps(met, ensure_ascii=False))


if __name__ == "__main__":
    main()
