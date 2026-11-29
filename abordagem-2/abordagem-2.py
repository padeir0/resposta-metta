#!/usr/bin/env python3
"""Programa 14: abordagem B, subtração de fundo + YOLO só dentro das blobs.

Primeiro o programa obtém o fundo, que é a mediana de um trecho do vídeo sem ninguém (gerada a partir do próprio vídeo e salva em PNG) ou um PNG pronto indicado em `fundo` no JSON; depois compara cada quadro com ele em YCrCb para achar as blobs (regiões que mudaram), liga cada blob entre frames por IoU e, de tempos em tempos, roda o YOLO no recorte dela para votar "pessoa", "grupo" e/ou "bagagem", valendo o rótulo que aparece em pelo menos `min_votes` das últimas `vote_window` execuções. Uma blob só de bagagem está sozinha quando nenhum indivíduo ou grupo está a no máximo `abandon_distance` pixels dela (menor distância entre as caixas) e estacionária quando o centro da caixa ficou a no máximo `stationary_tolerance` pixels do ponto onde parou por `stationary_time` segundos; o cronômetro começa quando as duas condições valem juntas, só zera depois de `abandon_grace` segundos seguidos sem cumpri-las e, ao chegar em `time_to_abandon` segundos, a blob vira abandonada, estado final que fica desenhado até o fim do vídeo (o tempo é o do vídeo, frame / fps). O único argumento obrigatório é o vídeo e todo o resto vem de 14-blobs.json, ao lado do script; com `--background` o programa só gera o PNG do fundo e termina. Uso: python 14-blobs.py video.mp4 [--background]. Detalhes e dependências em 14-blobs.md.
"""
import argparse
import json
import math
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# import torch
# torch.backends.nnpack.set_flags(False)  # silencia o aviso do NNPACK

import cv2
import numpy as np
from ultralytics import YOLO

CONFIG = Path(__file__).with_suffix(".json")   # abordagem-2.json, na mesma pasta do script

PERSON_NAMES = {"person", "people"}
LUGGAGE_NAMES = {"backpack", "handbag", "suitcase", "luggage"}

# Rótulos de voto.
PESSOA, GRUPO, BAGAGEM = "pessoa", "grupo", "bagagem"

# (rótulo de pessoas, tem bagagem) -> texto desenhado (sem acento: o cv2.putText não desenha).
TEXTOS = {
    (None, False): "nao identificado",
    (PESSOA, False): "individuo",
    (PESSOA, True): "individuo com bagagem",
    (GRUPO, False): "grupo",
    (GRUPO, True): "grupo com bagagem",
    (None, True): "bagagem",
}
TEXTO_ABANDONADA = "bagagem abandonada"
TEXTO_ESTACIONARIA = "bagagem estacionaria"   # o cronômetro começou a contar

# Cores (BGR).
COR_PESSOAS = (0, 220, 0)        # verde: só pessoas
COR_BAGAGEM = (0, 165, 255)      # laranja: só bagagem
COR_AMBOS = (0, 255, 255)        # amarelo: pessoas e bagagem
COR_NENHUMA = (180, 180, 180)    # cinza: nao identificado / analisando
COR_PADDING = (255, 255, 0)      # ciano: recorte enviado ao YOLO
COR_ABANDONADA = (0, 0, 255)     # vermelho: bagagem abandonada

# Cores de "mascara" (BGR).
MASCARA_Y = (255, 80, 0)         # azul: passou só pelo limiar de Y
MASCARA_CBCR = (255, 0, 255)     # magenta: passou só pelo limiar de CbCr
MASCARA_AMBOS = (255, 255, 255)  # branco: passou pelos dois


# ------------------------------------------------------------------------------------
# Configuração (JSON) e argumentos
# ------------------------------------------------------------------------------------

@dataclass
class Config:
    """Todos os campos são opcionais no JSON; o que faltar usa o padrão daqui."""

    saida: str = "output/blobs.mp4"      # vídeo de saída

    # Fundo. Com `fundo` preenchido, esse PNG é usado; senão o fundo é gerado e salvo em
    # `fundo_saida`. Com --background o fundo é sempre gerado.
    fundo: Optional[str] = None          # PNG de fundo pronto (null = gerar um novo)
    fundo_saida: str = "background.png"  # onde salvar o fundo gerado
    fundo_inicio: float = 0.0            # tempo em segundos do vídeo em que o trecho SEM NINGUÉM começa
    fundo_segundos: float = 0.5          # duração do trecho (em segundos)
    fundo_passo: int = 1                 # usa 1 quadro a cada N do trecho
    blur: int = 5                        # blur gaussiano (ímpar): no fundo ao gerar e em cada quadro

    # Máscara (o que mudou em relação ao fundo).
    scale: float = 0.5                   # escala da imagem da máscara, de 0 a 1 (1 = original)
    limiar_y: int = 25                   # |ΔY| mínimo, de 0 a 255
    limiar_cbcr: int = 30                # |ΔCr| + |ΔCb| mínimo, de 0 a 254
    mascara: bool = False                # pinta no vídeo quem passou em cada limiar (para ajustar)

    # Blobs, em pixels da resolução ORIGINAL, mesmo com scale < 1.
    area_min: int = 400                  # área mínima da blob já junta (em px²)
    kernel: int = 5                      # kernel da morfologia
    join_distance: float = 10.0          # pedaços mais perto que isso viram uma blob só
    blob_padding: float = 0.1            # margem do recorte do YOLO, em fração da blob
    iou_threshold: float = 0.30          # IoU mínimo para ligar uma blob à lembrada
    missing_grace: float = 2.0           # s sem ver a blob até esquecê-la

    # YOLO e votos.
    model: str = "yolo26n.pt"            # modelo do YOLO (.pt ou pasta OpenVINO)
    conf: float = 0.10                   # confiança mínima de uma detecção
    imgsz: int = 192                     # tamanho com que o YOLO recebe cada recorte
    unid_stride: int = 5                 # frames entre execuções do YOLO numa blob NAO identificada
    id_stride: int = 10                  # frames entre execuções do YOLO numa blob identificada
    min_votes: float = 0.4               # fração da janela em que o rótulo precisa aparecer
    vote_window: int = 10                # quantas execuções recentes do YOLO entram na votação

    # Abandono.
    time_to_abandon: float = 10.0        # tempo em segundos sozinha e parada até virar abandonada
    abandon_distance: float = 50.0       # minima distância em pixels da bagagem até um individuo/grupo para ser considerada abandonada
    abandon_grace: float = 1.0           # tempo em segundos seguidos sem cumprir as condições para zerar o cronômetro
    stationary_time: float = 2.0         # tempo em segundos parada para contar como estacionária
    stationary_tolerance: float = 15.0   # quantidade em pixels que o centro pode se mexer e ainda contar como parada

    debug: bool = False                  # mostra ID, votos da janela e quando o YOLO volta


def ler_argumentos():
    p = argparse.ArgumentParser(description="Abandono de bagagem por subtração de fundo + YOLO. "
                                            f"Configuração em {CONFIG.name}.")
    p.add_argument("video", help="vídeo original")
    p.add_argument("--background", action="store_true",
                   help="só gera o PNG do fundo (em `fundo_saida`) e termina, sem rodar o YOLO")
    args = p.parse_args()
    return args.video, args.background


def carregar_config(caminho=CONFIG):
    try:
        with open(caminho, encoding="utf-8") as f:
            cfg = Config(**json.load(f))
    except (OSError, json.JSONDecodeError, TypeError) as erro:
        sys.exit(f"Configuração inválida ({caminho}): {erro}")

    if cfg.blur < 1 or cfg.blur % 2 == 0:
        sys.exit("blur precisa ser ímpar e positivo.")
    if cfg.fundo_segundos <= 0 or cfg.fundo_inicio < 0 or cfg.fundo_passo < 1:
        sys.exit("fundo_segundos precisa ser positivo, fundo_inicio não negativo e fundo_passo pelo menos 1.")
    if cfg.unid_stride < 1 or cfg.id_stride < 1 or cfg.vote_window < 1:
        sys.exit("unid_stride, id_stride e vote_window precisam ser pelo menos 1.")
    if not 0 < cfg.min_votes <= 1:
        sys.exit("min_votes precisa estar entre 0 (exclusivo) e 1.")
    if not 0 < cfg.scale <= 1:
        sys.exit("scale precisa estar entre 0 (exclusivo) e 1.")
    if not 0 <= cfg.limiar_y <= 255 or not 0 <= cfg.limiar_cbcr <= 254:
        sys.exit("limiar_y precisa estar entre 0 e 255, e limiar_cbcr entre 0 e 254.")
    if cfg.join_distance < 0 or cfg.blob_padding < 0:
        sys.exit("join_distance e blob_padding não podem ser negativos.")
    if cfg.time_to_abandon <= 0:
        sys.exit("time_to_abandon precisa ser positivo.")
    if min(cfg.abandon_distance, cfg.abandon_grace, cfg.stationary_time,
           cfg.stationary_tolerance, cfg.missing_grace) < 0:
        sys.exit("Tempos e distâncias não podem ser negativos.")
    return cfg


# ------------------------------------------------------------------------------------
# Geometria de caixas (x, y, w, h)
# ------------------------------------------------------------------------------------

def distancia_entre_caixas(a, b):
    """Menor distância entre duas caixas. É 0 se se tocam ou se sobrepõem."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(0, max(ax, bx) - min(ax + aw, bx + bw))
    dy = max(0, max(ay, by) - min(ay + ah, by + bh))
    return math.hypot(dx, dy)


def iou(a, b):
    """IoU entre duas caixas."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    uniao = aw * ah + bw * bh - inter
    return inter / uniao if uniao > 0 else 0.0


def adicionar_padding(caixa, proporcao, largura_img, altura_img):
    """Aumenta a caixa em `proporcao` do seu tamanho em cada lado, sem sair da imagem."""
    x, y, w, h = caixa
    pad_x = round(w * proporcao)
    pad_y = round(h * proporcao)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(largura_img, x + w + pad_x)
    y2 = min(altura_img, y + h + pad_y)
    return (x1, y1, x2 - x1, y2 - y1)


def juntar_blobs(componentes, distancia):
    """Funde pedaços próximos (union-find). Devolve a lista de (caixa, área total)."""
    n = len(componentes)
    pai = list(range(n))

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if distancia_entre_caixas(componentes[i][0], componentes[j][0]) < distancia:
                pai[raiz(i)] = raiz(j)

    grupos = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(componentes[i])

    blobs = []
    for grupo in grupos.values():
        x1 = min(c[0][0] for c in grupo)
        y1 = min(c[0][1] for c in grupo)
        x2 = max(c[0][0] + c[0][2] for c in grupo)
        y2 = max(c[0][1] + c[0][3] for c in grupo)
        blobs.append(((x1, y1, x2 - x1, y2 - y1), sum(c[1] for c in grupo)))
    return blobs


# ------------------------------------------------------------------------------------
# Passo 1: o fundo
# ------------------------------------------------------------------------------------

def gerar_fundo(video, cfg):
    """Gera o fundo e o salva em `fundo_saida`.

    O fundo é a MEDIANA, pixel a pixel e canal a canal, de 1 quadro a cada `fundo_passo`
    do trecho [fundo_inicio, fundo_inicio + fundo_segundos], seguida do blur gaussiano.
    O trecho precisa estar sem ninguém: a mediana ignora quem aparece em menos da metade
    dos quadros usados, mas não quem fica parado a maior parte do trecho.
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"Não consegui abrir o vídeo: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    primeiro = round(cfg.fundo_inicio * fps)       # frame em que o trecho começa
    quantidade = round(cfg.fundo_segundos * fps)   # frames do trecho

    # Pula até o início lendo quadro a quadro: o seek do OpenCV em H.264 pode errar
    # alguns quadros, e grab() não converte a imagem, então é barato.
    for _ in range(primeiro):
        if not cap.grab():
            sys.exit(f"O vídeo acaba antes de fundo_inicio = {cfg.fundo_inicio} s.")

    quadros = []   # os quadros usados; a mediana precisa de todos de uma vez
    lidos = 0      # quadros percorridos no trecho (usados ou pulados)
    for k in range(quantidade):
        if k % cfg.fundo_passo == 0:
            ok, frame = cap.read()
            if ok:
                quadros.append(frame)
        else:
            ok = cap.grab()
        if not ok:
            break
        lidos += 1
    cap.release()

    if not quadros:
        sys.exit("Nenhum quadro foi lido no trecho do fundo (confira fundo_inicio e fundo_segundos).")

    fundo = np.median(np.stack(quadros), axis=0)
    fundo = np.clip(np.rint(fundo), 0, 255).astype(np.uint8)
    fundo = cv2.GaussianBlur(fundo, (cfg.blur, cfg.blur), 0)

    if not cv2.imwrite(cfg.fundo_saida, fundo):
        sys.exit(f"Não consegui salvar o fundo em {cfg.fundo_saida}")
    print(f"Fundo: mediana de {len(quadros)} quadros ({primeiro / fps:.1f} s a "
          f"{(primeiro + lidos) / fps:.1f} s, 1 a cada {cfg.fundo_passo}), salvo em {cfg.fundo_saida}")
    return fundo


def carregar_fundo(caminho):
    """Lê um PNG de fundo já pronto (em cor)."""
    fundo = cv2.imread(caminho, cv2.IMREAD_UNCHANGED)
    if fundo is None:
        sys.exit(f"Não consegui abrir a imagem de fundo: {caminho}")
    if fundo.ndim != 3 or fundo.shape[2] != 3:
        sys.exit(f"{caminho} não é colorido (BGR). Gere o fundo com --background.")
    return fundo


# ------------------------------------------------------------------------------------
# Passo 2: blobs (subtração de fundo)
# ------------------------------------------------------------------------------------

class DetectorDeBlobs:
    """Quadro -> lista de (blob, blob com padding), em pixels da imagem original.

    A máscara é calculada em uma imagem reduzida de `tamanho`, em YCrCb. Fundo e quadro
    passam pelos mesmos filtros: blur em resolução cheia (o fundo já vem com ele),
    redução por área e conversão para YCrCb. A conversão é afim, então fazê-la depois
    da redução dá o mesmo resultado (a menos de arredondamento) e custa menos.

    Um pixel é primeiro plano quando muda o bastante em QUALQUER uma das duas partes:
    |ΔY| > limiar_y (luminância) ou |ΔCr| + |ΔCb| > limiar_cbcr (cor sem o brilho).

    Depois de cada encontrar(), `limiares` guarda as duas máscaras antes da morfologia
    (passou pelo Y, passou pelo CbCr), na resolução reduzida, para a opção "mascara".
    """

    def __init__(self, fundo, cfg):
        self.cfg = cfg
        self.altura, self.largura = fundo.shape[:2]
        self.reduzir = cfg.scale < 1

        if self.reduzir:
            self.tamanho = (max(1, round(self.largura * cfg.scale)),
                            max(1, round(self.altura * cfg.scale)))
            fundo = cv2.resize(fundo, self.tamanho, interpolation=cv2.INTER_AREA)
        else:
            self.tamanho = (self.largura, self.altura)

        # Fatores reais de volta para a resolução original (o tamanho foi arredondado).
        self.fx = self.largura / self.tamanho[0]
        self.fy = self.altura / self.tamanho[1]

        # Kernel em pixels da imagem reduzida: ímpar e no mínimo 3.
        lado = cfg.kernel if not self.reduzir else max(3, round(cfg.kernel * cfg.scale) | 1)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lado, lado))

        # Canais do fundo, separados uma vez só. A ordem do OpenCV é Y, Cr, Cb.
        self.fundo = cv2.split(cv2.cvtColor(fundo, cv2.COLOR_BGR2YCrCb))
        self.limiares = None

    def mascara(self, frame):
        frame = cv2.GaussianBlur(frame, (self.cfg.blur, self.cfg.blur), 0)
        if self.reduzir:
            frame = cv2.resize(frame, self.tamanho, interpolation=cv2.INTER_AREA)
        y, cr, cb = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb))
        fy, fcr, fcb = self.fundo

        # Luminância: |ΔY|.
        _, passou_y = cv2.threshold(cv2.absdiff(y, fy), self.cfg.limiar_y, 255,
                                    cv2.THRESH_BINARY)
        # Cor: |ΔCr| + |ΔCb|. cv2.add satura em 255 (uint8); como limiar_cbcr <= 254,
        # a comparação "> limiar" continua certa para somas acima de 255.
        diferenca_cor = cv2.add(cv2.absdiff(cr, fcr), cv2.absdiff(cb, fcb))
        _, passou_cbcr = cv2.threshold(diferenca_cor, self.cfg.limiar_cbcr, 255,
                                       cv2.THRESH_BINARY)
        self.limiares = (passou_y, passou_cbcr)

        mascara = cv2.bitwise_or(passou_y, passou_cbcr)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, self.kernel)
        return cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, self.kernel)

    def componentes(self, mascara):
        """Pedaços da máscara como (caixa, área), já em pixels originais."""
        n, _, stats, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
        pedacos = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            x1 = int(x * self.fx)
            y1 = int(y * self.fy)
            x2 = min(self.largura, math.ceil((x + w) * self.fx))
            y2 = min(self.altura, math.ceil((y + h) * self.fy))
            pedacos.append(((x1, y1, x2 - x1, y2 - y1), area * self.fx * self.fy))
        return pedacos

    def encontrar(self, frame):
        c = self.cfg
        blobs = juntar_blobs(self.componentes(self.mascara(frame)), c.join_distance)
        return [(caixa, adicionar_padding(caixa, c.blob_padding, self.largura, self.altura))
                for caixa, area in blobs if area >= c.area_min]


# ------------------------------------------------------------------------------------
# Uma blob lembrada entre frames: janela de votos, agenda do YOLO e cronômetro
# ------------------------------------------------------------------------------------

class Blob:
    def __init__(self, tamanho_janela, indice):
        self.caixa = None             # (x, y, w, h) sem padding
        self.padding = None           # (x, y, w, h) com padding: o recorte do YOLO
        self.visto_em = 0.0           # tempo do vídeo, em segundos, da última aparição
        self.janela = deque(maxlen=tamanho_janela)   # votos (tupla) de cada execução
        self.proxima_rodada = indice  # frame a partir do qual o YOLO roda de novo

        # Abandono (só se aplica a uma blob de bagagem sozinha).
        self.sozinha_desde = None       # tempo do vídeo em que a contagem começou (None: parada)
        self.interrompida_desde = None  # desde quando ela deixou de estar sozinha
        self.abandonada = False         # True é final: sem YOLO, rótulo e alerta congelados
        self.abandonada_em = None       # tempo do vídeo em que virou alerta

        # Estacionária: a posição de referência e desde quando a blob está perto dela.
        self.ancora = None              # (x, y) do centro da caixa quando ela parou
        self.parada_desde = None        # tempo do vídeo em que parou

    def contagem(self):
        return Counter(voto for votos in self.janela for voto in votos)

    def rotulos(self, min_votes):
        """(rótulo de pessoas ou None, tem bagagem) a partir da janela de votos."""
        execucoes = len(self.janela)
        contagem = self.contagem()

        def valido(rotulo):
            return execucoes > 0 and contagem[rotulo] / execucoes >= min_votes

        if valido(PESSOA) and valido(GRUPO):
            # Só acontece com min_votes <= 0.5. Fica o mais votado (empate: grupo).
            pessoas = GRUPO if contagem[GRUPO] >= contagem[PESSOA] else PESSOA
        elif valido(GRUPO):
            pessoas = GRUPO
        elif valido(PESSOA):
            pessoas = PESSOA
        else:
            pessoas = None
        return pessoas, valido(BAGAGEM)

    def identificada(self, min_votes):
        pessoas, bagagem = self.rotulos(min_votes)
        return pessoas is not None or bagagem

    def atualizar_parada(self, t_video, tolerancia):
        """Chamado a cada frame em que a blob aparece, com a caixa já atualizada."""
        x, y, w, h = self.caixa
        centro = (x + w / 2, y + h / 2)
        if (self.ancora is None
                or math.hypot(centro[0] - self.ancora[0], centro[1] - self.ancora[1]) > tolerancia):
            self.ancora = centro
            self.parada_desde = t_video

    def estacionaria(self, t_video, tempo):
        """True se a blob está parada há pelo menos `tempo` segundos."""
        return self.parada_desde is not None and t_video - self.parada_desde >= tempo

    def so_bagagem(self, min_votes):
        """True se o rótulo válido é bagagem, sem pessoa nem grupo."""
        pessoas, bagagem = self.rotulos(min_votes)
        return pessoas is None and bagagem

    def atualizar_isolamento(self, sozinha, t_video, tolerancia):
        """Cronômetro de abandono. `sozinha`: neste frame é bagagem sem acompanhante.

        A contagem só zera depois de `tolerancia` segundos seguidos sem estar sozinha;
        uma interrupção mais curta é ignorada.
        """
        if sozinha:
            self.interrompida_desde = None
            if self.sozinha_desde is None:
                self.sozinha_desde = t_video
            return
        if self.interrompida_desde is None:
            self.interrompida_desde = t_video
        if t_video - self.interrompida_desde >= tolerancia:
            self.sozinha_desde = None

    def texto_e_cor(self, min_votes):
        if not self.janela:
            return "analisando", COR_NENHUMA
        pessoas, bagagem = self.rotulos(min_votes)
        if pessoas and bagagem:
            cor = COR_AMBOS
        elif pessoas:
            cor = COR_PESSOAS
        elif bagagem:
            cor = COR_BAGAGEM
        else:
            cor = COR_NENHUMA
        return TEXTOS[(pessoas, bagagem)], cor


class MemoriaDeBlobs:
    """Liga as blobs de cada frame às lembradas, por IoU (guloso, um para um)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.blobs = {}        # id -> Blob
        self.proximo_id = 1

    def atualizar(self, encontradas, indice, t_video):
        """encontradas: lista de (caixa, padding). Devolve [(id, Blob)] presentes no frame."""
        c = self.cfg
        pares = []
        for id_, b in self.blobs.items():
            for i, (caixa, _) in enumerate(encontradas):
                valor = iou(b.caixa, caixa)
                if valor >= c.iou_threshold:
                    pares.append((valor, id_, i))
        pares.sort(reverse=True)

        id_da_blob = {}
        ids_usados = set()
        for _, id_, i in pares:
            if id_ in ids_usados or i in id_da_blob:
                continue
            ids_usados.add(id_)
            id_da_blob[i] = id_

        presentes = []
        for i, (caixa, padding) in enumerate(encontradas):
            id_ = id_da_blob.get(i)
            if id_ is None:
                id_ = self.proximo_id
                self.proximo_id += 1
                self.blobs[id_] = Blob(c.vote_window, indice)
            b = self.blobs[id_]
            b.caixa, b.padding, b.visto_em = caixa, padding, t_video
            b.atualizar_parada(t_video, c.stationary_tolerance)
            presentes.append((id_, b))

        # Esquece blobs que sumiram há mais de missing_grace segundos. As abandonadas
        # ficam para sempre: o alerta não some, e a ligação por IoU evita duplicá-lo.
        for id_ in [k for k, b in self.blobs.items()
                    if not b.abandonada and t_video - b.visto_em > c.missing_grace]:
            del self.blobs[id_]

        return presentes


# ------------------------------------------------------------------------------------
# YOLO: votos de uma blob
# ------------------------------------------------------------------------------------

class Rotulador:
    """Roda o YOLO no recorte de uma blob e devolve os votos. Conta quantas vezes rodou."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.execucoes = 0     # quantas vezes o YOLO rodou (uma por recorte)
        self.modelo = YOLO(cfg.model, task="detect")
        nomes = self.modelo.names
        if isinstance(nomes, list):
            nomes = dict(enumerate(nomes))
        self.classes = [i for i, n in nomes.items() if str(n).lower() in PERSON_NAMES | LUGGAGE_NAMES]
        if not self.classes:
            sys.exit(f"O modelo não tem classes de pessoa ou bagagem. Classes dele: {nomes}")

    def votos(self, frame, blob):
        """De 0 a 2 votos conforme o que há DENTRO da blob (centro da detecção dentro da
        blob sem padding): "pessoa" (exatamente 1), "grupo" (2 ou mais), "bagagem" (1 ou mais)."""
        px, py, pw, ph = blob.padding
        recorte = frame[py:py + ph, px:px + pw]
        if recorte.size == 0:
            return ()

        resultado = self.modelo.predict(recorte, imgsz=self.cfg.imgsz, conf=self.cfg.conf,
                                        classes=self.classes, verbose=False)[0]
        self.execucoes += 1

        bx, by, bw, bh = blob.caixa
        pessoas = bagagens = 0
        for caixa, classe in zip(resultado.boxes.xyxy.tolist(), resultado.boxes.cls.tolist()):
            # Centro da detecção, das coordenadas do recorte para as do frame.
            cx = px + (caixa[0] + caixa[2]) / 2
            cy = py + (caixa[1] + caixa[3]) / 2
            if not (bx <= cx <= bx + bw and by <= cy <= by + bh):
                continue  # só na margem do padding: pertence a outra blob

            nome = str(resultado.names[int(classe)]).lower()
            if nome in PERSON_NAMES:
                pessoas += 1
            elif nome in LUGGAGE_NAMES:
                bagagens += 1

        votos = []
        if pessoas == 1:
            votos.append(PESSOA)
        elif pessoas >= 2:
            votos.append(GRUPO)
        if bagagens >= 1:
            votos.append(BAGAGEM)
        return tuple(votos)


# ------------------------------------------------------------------------------------
# Abandono
# ------------------------------------------------------------------------------------

def tem_acompanhante(blob, presentes, cfg):
    """True se um individuo ou grupo está a abandon_distance pixels ou menos da blob."""
    for _, outra in presentes:
        if outra is blob:
            continue
        pessoas, _ = outra.rotulos(cfg.min_votes)
        if pessoas is None:
            continue   # nao identificada, analisando ou só bagagem: não conta
        if distancia_entre_caixas(blob.caixa, outra.caixa) <= cfg.abandon_distance:
            return True
    return False


def verificar_abandono(presentes, t_video, cfg):
    """Atualiza o cronômetro das bagagens sozinhas. Devolve [(id, Blob)] que viraram alerta."""
    novas = []
    for id_, b in presentes:
        if b.abandonada:
            continue   # final: não muda mais
        sozinha = (b.so_bagagem(cfg.min_votes)
                   and b.estacionaria(t_video, cfg.stationary_time)
                   and not tem_acompanhante(b, presentes, cfg))
        b.atualizar_isolamento(sozinha, t_video, cfg.abandon_grace)
        if b.sozinha_desde is not None and t_video - b.sozinha_desde >= cfg.time_to_abandon:
            b.abandonada = True
            b.abandonada_em = t_video
            novas.append((id_, b))
    return novas


# ------------------------------------------------------------------------------------
# Passo 3: análise e desenho de cada frame
# ------------------------------------------------------------------------------------

def analisar(frame, indice, t_video, detector, memoria, rotulador, cfg, alertas):
    """Blobs, votos do YOLO e abandono de um frame.

    Devolve as blobs presentes no frame, [(id, Blob)]. Cada alerta novo entra em `alertas`
    como (id da blob, instante do alerta, instante em que ficou sozinha).
    """
    # 1. Blobs do frame e ligação com as lembradas: todo frame, é barato.
    presentes = memoria.atualizar(detector.encontrar(frame), indice, t_video)

    # 2. YOLO nas blobs cuja vez chegou. O próximo intervalo depende de a blob estar
    #    identificada depois do voto novo.
    for _, b in presentes:
        if b.abandonada:
            continue   # alerta final: não passa mais pelo YOLO
        if indice >= b.proxima_rodada:
            b.janela.append(rotulador.votos(frame, b))
            stride = cfg.id_stride if b.identificada(cfg.min_votes) else cfg.unid_stride
            b.proxima_rodada = indice + stride

    # 3. Abandono: cronômetro de cada bagagem sozinha e alertas novos (sem YOLO).
    for id_, b in verificar_abandono(presentes, t_video, cfg):
        alertas.append((id_, t_video, b.sozinha_desde))

    return presentes


def desenhar_blob(imagem, id_, b, indice, t_video, cfg):
    x, y, w, h = b.caixa
    px, py, pw, ph = b.padding

    if b.abandonada:
        texto, cor, espessura = TEXTO_ABANDONADA, COR_ABANDONADA, 3
    else:
        texto, cor = b.texto_e_cor(cfg.min_votes)
        if b.sozinha_desde is not None:
            texto = TEXTO_ESTACIONARIA   # o cronômetro está contando
        espessura = 2
        # O recorte só interessa enquanto a blob ainda passa pelo YOLO.
        cv2.rectangle(imagem, (px, py), (px + pw, py + ph), COR_PADDING, 1)
    cv2.rectangle(imagem, (x, y), (x + w, y + h), cor, espessura)

    linhas = [texto]
    if b.sozinha_desde is not None:
        sozinha = t_video - b.sozinha_desde
        if b.abandonada:
            linhas.append(f"sozinha ha {sozinha:.1f} s")
        else:
            linhas.append(f"sozinha {sozinha:.1f}/{cfg.time_to_abandon:g} s")
    if cfg.debug:
        if b.abandonada:
            linhas.append(f"#{id_} congelada (alerta em {b.abandonada_em:.1f} s)")
        else:
            votos = " ".join(f"{k}={v}" for k, v in sorted(b.contagem().items())) or "sem votos"
            parada = t_video - b.parada_desde if b.parada_desde is not None else 0.0
            linhas.append(f"#{id_} janela={len(b.janela)}/{cfg.vote_window} {votos} "
                          f"yolo+{b.proxima_rodada - indice} parada {parada:.1f} s")

    # Debaixo da blob; se não couber, acima dela.
    y_texto = py + ph + 16
    if y_texto + 16 * (len(linhas) - 1) > imagem.shape[0] - 4:
        y_texto = max(16, py - 6 - 16 * (len(linhas) - 1))
    for k, linha in enumerate(linhas):
        cv2.putText(imagem, linha, (px, y_texto + 16 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, cor, 2, cv2.LINE_AA)


def pintar_limiares(imagem, passou_y, passou_cbcr):
    """Opção "mascara": pinta, com 50% de opacidade, quem passou em cada limiar."""
    tamanho = (imagem.shape[1], imagem.shape[0])
    so_y = cv2.resize(passou_y, tamanho, interpolation=cv2.INTER_NEAREST) > 0
    so_cbcr = cv2.resize(passou_cbcr, tamanho, interpolation=cv2.INTER_NEAREST) > 0
    ambos = so_y & so_cbcr

    camada = imagem.copy()
    camada[so_y] = MASCARA_Y
    camada[so_cbcr] = MASCARA_CBCR
    camada[ambos] = MASCARA_AMBOS
    cv2.addWeighted(camada, 0.5, imagem, 0.5, 0, dst=imagem)


def desenhar(frame, presentes, memoria, detector, indice, t_video, cfg):
    """Desenha direto no frame (o YOLO já usou os recortes limpos)."""
    if cfg.mascara:
        pintar_limiares(frame, *detector.limiares)
    ids_presentes = {id_ for id_, _ in presentes}
    for id_, b in presentes:
        desenhar_blob(frame, id_, b, indice, t_video, cfg)
    # Abandonada que não foi detectada neste frame fica no último lugar visto.
    for id_, b in memoria.blobs.items():
        if b.abandonada and id_ not in ids_presentes:
            desenhar_blob(frame, id_, b, indice, t_video, cfg)


# ------------------------------------------------------------------------------------
# Vídeo, laço principal e relatório
# ------------------------------------------------------------------------------------

@dataclass
class Resultado:
    frames: int           # frames processados
    segundos: float       # tempo gasto, do relógio
    fps_video: float
    execucoes_yolo: int   # quantas vezes o YOLO rodou
    alertas: list         # (id da blob, instante do alerta, instante em que ficou sozinha)


def abrir_video(video, fundo, cfg):
    """Devolve (leitor, escritor, fps do vídeo). Confere se o fundo tem o tamanho do vídeo."""
    leitor = cv2.VideoCapture(video)
    if not leitor.isOpened():
        sys.exit(f"Não consegui abrir o vídeo: {video}")
    fps = leitor.get(cv2.CAP_PROP_FPS) or 30.0
    largura = int(leitor.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(leitor.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fundo.shape[:2] != (altura, largura):
        sys.exit(f"O fundo é {fundo.shape[1]}x{fundo.shape[0]}, mas o vídeo é {largura}x{altura}. "
                 f"Gere o fundo a partir deste mesmo vídeo (--background).")

    escritor = cv2.VideoWriter(cfg.saida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (largura, altura))
    if not escritor.isOpened():
        sys.exit(f"Não consegui criar o vídeo de saída: {cfg.saida}")
    return leitor, escritor, fps


def processar_video(video, fundo, cfg):
    """Lê, analisa, desenha e escreve cada frame. Devolve um Resultado."""
    leitor, escritor, fps_video = abrir_video(video, fundo, cfg)
    total = int(leitor.get(cv2.CAP_PROP_FRAME_COUNT))

    detector = DetectorDeBlobs(fundo, cfg)
    memoria = MemoriaDeBlobs(cfg)
    rotulador = Rotulador(cfg)
    alertas = []

    indice = 0
    inicio = time.perf_counter()
    try:
        while True:
            ok, frame = leitor.read()
            if not ok:
                break
            t_video = indice / fps_video
            presentes = analisar(frame, indice, t_video, detector, memoria, rotulador, cfg, alertas)
            desenhar(frame, presentes, memoria, detector, indice, t_video, cfg)
            escritor.write(frame)
            indice += 1
            sys.stdout.write(f"\rframe {indice}/{total}")
            sys.stdout.flush()
    finally:
        leitor.release()
        escritor.release()
    return Resultado(indice, time.perf_counter() - inicio, fps_video, rotulador.execucoes, alertas)


def relatorio_final(r, cfg):
    fps_medio = r.frames / r.segundos
    print(f"Pronto: {r.frames} frames em {r.segundos:.1f} s, salvos em {cfg.saida}")
    print(f"FPS médio: {fps_medio:.1f} (o vídeo tem {r.fps_video:.1f} fps: "
          f"{fps_medio / r.fps_video:.2f}x o tempo real)")
    print(f"YOLO rodou {r.execucoes_yolo} vezes ({r.execucoes_yolo / r.frames:.2f} por frame)")
    print(f"Alertas de bagagem abandonada: {len(r.alertas)}")
    for id_, t_alerta, t_sozinha in r.alertas:
        print(f"  blob #{id_}: sozinha desde {t_sozinha:.1f} s, alerta em {t_alerta:.1f} s do vídeo")


def main():
    video, so_fundo = ler_argumentos()
    cfg = carregar_config()

    # 1. Fundo: o PNG do JSON, se houver; senão (ou com --background) gera um novo.
    if cfg.fundo and not so_fundo:
        fundo = carregar_fundo(cfg.fundo)
    else:
        fundo = gerar_fundo(video, cfg)
    if so_fundo:
        return

    # 2. Inferência no vídeo inteiro.
    resultado = processar_video(video, fundo, cfg)
    print()   # termina a linha de progresso
    if resultado.frames == 0:
        sys.exit("Nenhum frame foi processado.")

    # 3. Relatório.
    relatorio_final(resultado, cfg)


if __name__ == "__main__":
    main()
