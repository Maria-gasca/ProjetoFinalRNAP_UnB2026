# Segmentação Amodal e Consistência Temporal de Peças em Vídeos de Montagem Manual com Oclusão por Mãos

Projeto final da disciplina Redes Neurais e Aprendizado Profundo (2026/2), Departamento de Ciência da Computação, Universidade de Brasília.

## Problema e pergunta de pesquisa

Em uma bancada de montagem manual, as mãos do operador cobrem parcial ou temporariamente as peças manipuladas. Essa oclusão pode levar um sistema de visão computacional a confundir a mão com a peça, perder a identidade do objeto ao longo do vídeo ou estimar incorretamente sua forma.

**Pergunta de pesquisa:** como integrar técnicas de segmentação amodal e representação temporal para estimar a máscara completa de peças durante processos de montagem manual, mesmo quando essas peças estão parcialmente ocultas pelas mãos do operador?

## Abordagem

- **Técnica base:** SeC (*Segment Concept*, ICLR 2026), que constrói progressivamente uma representação do objeto ao longo do vídeo e preserva sua identidade. A peça é indicada por uma única caixa no primeiro quadro. O SeC produz máscaras modais, isto é, apenas a parte visível da peça.
- **Método proposto:** completamento amodal com memória temporal de forma, inspirado no HoloPart (ICLR 2026).
  1. A mão é segmentada por cor de pele (YCrCb), restrita à região da mesa.
  2. A oclusão é detectada quando a mão ocupa mais de 3% de um anel de 6 px em volta da máscara do SeC.
  3. Enquanto não há oclusão, a máscara da peça é guardada como modelo de forma.
  4. Durante a oclusão, o modelo é realinhado (rotação, escala e translação) para explicar a parte visível, e a forma é preenchida apenas dentro da região da mão.

![Visão geral](resultados/figuras/fig_pipeline.png)

## Resultados

Quatro clipes de 10 s (três câmeras, duas peças) da bancada experimental do grupo de pesquisa. O SeC manteve a identidade da peça nos quatro clipes.

**Oclusão sintética com mãos reais** (1.598 ensaios; IoU de 0 a 1):

| Clipe | SeC | Fecho convexo | Memória sem alinhamento | pix2gestalt | **Proposto** |
|---|---|---|---|---|---|
| Frontal, peça longa | 0,524 | 0,724 | 0,878 | 0,790 | **0,962** |
| Esquerda, peça longa | 0,571 | 0,725 | 0,861 | 0,794 | **0,950** |
| Direita, peça longa | 0,654 | 0,699 | 0,896 | 0,784 | **0,964** |
| Frontal, peça pequena | 0,179 | 0,447 | 0,797 | 0,541 | **0,898** |
| **Todos os ensaios** | 0,482 | 0,649 | 0,858 | 0,728 | **0,944** |
| IoU da região oculta | 0,000 | 0,322 | 0,738 | 0,516 | **0,898** |

O método proposto supera o pix2gestalt (CVPR 2024, usado com o código e os pesos oficiais, sem ajuste fino) em 97,1% dos ensaios pareados.

**Vídeos reais:** nos 764 quadros em que o SeC perde mais de 10% da área da peça, a máscara do SeC cobre em média 72% da peça; com o método proposto, 104%.

![Resultados qualitativos](resultados/figuras/fig_qualitativa.png)

**Limitações:** o método supõe movimento aproximadamente plano; quando a peça gira em 3D ou é encaixada em outra (final do clipe `camara_1_frontal_9s`), o modelo de forma 2D deixa de corresponder à vista atual.

**Custo** (estação de trabalho com CPU AMD Ryzen 9 9900X e GPU NVIDIA RTX 4080 SUPER de 16 GB, clipes de 300 quadros): SeC, 77 ms por quadro e pico de 9,1 GB de memória de GPU; método proposto, 23 ms por quadro em CPU; pix2gestalt, 10,7 s por quadro em GPU.

## Estrutura

```
notebooks/SeC_Colab_T4.ipynb          Notebook do Google Colab (SeC + método proposto)
sec/executar_sec.py                   Execução do SeC sobre um clipe em GPU de 16 GB
amodal/completamento_amodal.py        Método proposto: completamento amodal com memória de forma
amodal/avaliacao_sintetica.py         Avaliação com oclusão sintética e métodos de comparação
amodal/executar_parte2.py             Completamento, avaliação, resumo e figura de um clipe
resultados/tabela_final_experimentos.csv
resultados/clipes/<clipe>/            Métricas do SeC, áreas por quadro e avaliação de cada clipe
resultados/figuras/                   Figuras do artigo e figuras por clipe
resultados/comparacao_frontal_3s.mp4  Vídeo: SeC (esquerda) e método proposto (direita)
```

## Reprodução

**Parte 1, SeC (GPU):** `notebooks/SeC_Colab_T4.ipynb`, seções 1 a 8, no Google Colab com GPU T4. Adaptações em relação ao repositório oficial do SeC:
- ambiente Python 3.10 isolado (`uv`), com `setuptools` e sem `flash-attn`;
- correção de um erro de digitação em `inference/modeling_sec.py` (linha 173, `==` no lugar de `=`);
- banco de memória do SAM 2 reduzido de 22 para 10 quadros (`--maskmem 10`);
- clipes de 10 s, com quadros e estado do SAM 2 na memória da CPU.

**Parte 2, método proposto (CPU):**
```bash
pip install -r requirements.txt
python amodal/executar_parte2.py --clipe resultados_sec/camara_1_frontal_3s --video camara_1_frontal.avi
```
A pasta do clipe contém `mascaras/` e `metricas.json`, gerados por `sec/executar_sec.py`. No quadro 0 do clipe a peça aparece inteira.

**Desempenho do SeC na Tesla T4 (Colab):** carga do modelo em cerca de 67 s, 0,78 quadro/s e pico de 11,1 GB de memória de GPU.

## Dados

Vídeos da bancada experimental do grupo de pesquisa: três câmeras fixas e sincronizadas, 640×480, 30 quadros/s. Os vídeos não estão incluídos no repositório.

## Referências

- ZHANG, Z. *et al.* Advancing complex video object segmentation via progressive concept construction (SeC). ICLR, 2026. Código: https://github.com/OpenIXCLab/SeC
- YANG, Y. *et al.* HoloPart: generative 3D part amodal segmentation. ICLR, 2026.
- CARION, N. *et al.* SAM 3: segment anything with concepts. ICLR, 2026.
- OZGUROGLU, E. *et al.* pix2gestalt: amodal segmentation by synthesizing wholes. CVPR, 2024 (referência externa usada nos experimentos).
