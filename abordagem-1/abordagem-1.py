#!/usr/bin/env python3
"""Programa 13: abordagem A, só YOLO com tracking no quadro inteiro.

O YOLO roda no quadro inteiro a cada `stride` frames, com o tracker embutido (ByteTrack), e o ID que ele dá a cada bagagem é a identidade dela entre os frames. Uma bagagem está sozinha quando nenhuma pessoa está a no máximo `abandon_distance` pixels dela (menor distância entre as caixas) e estacionária quando o centro da caixa ficou a no máximo `stationary_tolerance` pixels do ponto onde parou por `stationary_time` segundos; o cronômetro começa quando as duas condições valem juntas, só zera depois de `abandon_grace` segundos seguidos sem cumpri-las e, ao chegar em `time_to_abandon` segundos, a bagagem vira abandonada, estado final que fica desenhado até o fim do vídeo. O tempo é sempre o do vídeo (frame / fps), e uma bagagem não vista por mais de `missing_grace` segundos é esquecida. O único parâmetro do programa é o vídeo; todo o resto vem do arquivo 13-yolo.json, ao lado do script (campos da classe Config, todos opcionais): python 13-yolo.py video.mp4. Dependências: ultralytics, opencv-python.
"""
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# import torch
# torch.backends.nnpack.set_flags(False)  # silencia o aviso do NNPACK

import cv2
from ultralytics import YOLO

PESSOAS = {"person", "people"}
BAGAGENS = {"backpack", "handbag", "suitcase", "luggage"}

CONFIG = Path(__file__).with_suffix(".json")   # abordagem-1.json, ao lado do script

# Textos desenhados (sem acento).
TEXTO_PESSOA = "pessoa"
TEXTO_ACOMPANHADA = "bagagem acompanhada"
TEXTO_SOZINHA = "bagagem sozinha"
TEXTO_ESTACIONARIA = "bagagem estacionaria"   # o cronômetro começou a contar
TEXTO_ABANDONADA = "bagagem abandonada"

# Cores (BGR).
COR_PESSOA = (0, 220, 0)         # verde
COR_BAGAGEM = (0, 165, 255)      # laranja
COR_ABANDONADA = (0, 0, 255)     # vermelho

# ------------------------------------------------------------------------------------
# Configuração (JSON)
# ------------------------------------------------------------------------------------

@dataclass
class Config:
    saida: str = "abordagem-1.mp4"       # vídeo de saída
    model: str = "yolo26n.pt"            # modelo do YOLO (.pt ou pasta OpenVINO)
    tracker: str = "bytetrack.yaml"      # tracker do YOLO
    imgsz: int = 640                     # tamanho com que o YOLO recebe o quadro
    stride: int = 3                      # roda o YOLO a cada N frames
    conf: float = 0.15                   # confiança mínima para aceitar uma bagagem
    conf_pessoa: float = 0.25            # confiança mínima para aceitar uma pessoa
    missing_grace: float = 5.0           # segundos sem ver a bagagem até esquecê-la
    time_to_abandon: float = 10.0        # segundos sozinha e parada até virar abandonada
    abandon_distance: float = 50.0       # px: pessoa mais perto que isso = acompanhada
    abandon_grace: float = 1.0           # segundos seguidos sem cumprir as condições para zerar o cronômetro
    stationary_time: float = 2.0         # segundos parada para contar como estacionária
    stationary_tolerance: float = 15.0   # px que o centro pode se mexer e ainda contar como parada
    debug: bool = False                  # mostra ID, confiança, tempo parada e distância à pessoa


def carregar_config(caminho=CONFIG):
    try:
        with open(caminho, encoding="utf-8") as f:
            cfg = Config(**json.load(f))
    except (OSError, json.JSONDecodeError, TypeError) as erro:
        sys.exit(f"Configuração inválida ({caminho}): {erro}")

    if cfg.stride < 1:
        sys.exit("stride precisa ser pelo menos 1.")
    if not (0 < cfg.conf <= 1 and 0 < cfg.conf_pessoa <= 1):
        sys.exit("conf e conf_pessoa precisam estar entre 0 (exclusivo) e 1.")
    if cfg.time_to_abandon <= 0:
        sys.exit("time_to_abandon precisa ser positivo.")
    if min(cfg.missing_grace, cfg.abandon_distance, cfg.abandon_grace,
           cfg.stationary_time, cfg.stationary_tolerance) < 0:
        sys.exit("Tempos e distâncias não podem ser negativos.")
    return cfg


# ------------------------------------------------------------------------------------
# Detecção: YOLO + tracker
# ------------------------------------------------------------------------------------

def distancia_entre_caixas(a, b):
    """Menor distância entre duas caixas (x, y, w, h). É 0 se se tocam ou se sobrepõem."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(0, max(ax, bx) - min(ax + aw, bx + bw))
    dy = max(0, max(ay, by) - min(ay + ah, by + bh))
    return math.hypot(dx, dy)


class Detector:
    """Quadro -> (pessoas, bagagens), com as caixas em pixels originais (x, y, w, h).

    pessoas  = [(caixa, conf)]
    bagagens = [(id do tracker, caixa, conf)]; bagagem que o tracker ainda não numerou é ignorada.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.modelo = YOLO(cfg.model, task="detect")
        nomes = self.modelo.names
        if isinstance(nomes, list):
            nomes = dict(enumerate(nomes))
        self.classes = [i for i, n in nomes.items() if str(n).lower() in PESSOAS | BAGAGENS]
        if not self.classes:
            sys.exit(f"O modelo não tem classes de pessoa ou bagagem. Classes dele: {nomes}")

    def detectar(self, frame):
        c = self.cfg
        altura, largura = frame.shape[:2]
        # A chamada usa o menor dos dois limiares; cada classe é filtrada pelo seu.
        resultado = self.modelo.track(frame, persist=True, tracker=c.tracker, imgsz=c.imgsz,
                                      conf=min(c.conf, c.conf_pessoa), classes=self.classes,
                                      verbose=False)[0]
        caixas = resultado.boxes
        ids = caixas.id.int().tolist() if caixas.id is not None else [None] * len(caixas)

        pessoas, bagagens = [], []
        for (x1, y1, x2, y2), classe, conf, id_ in zip(
                caixas.xyxy.tolist(), caixas.cls.tolist(), caixas.conf.tolist(), ids):
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(largura, math.ceil(x2)), min(altura, math.ceil(y2))
            if x2 <= x1 or y2 <= y1:
                continue
            caixa = (x1, y1, x2 - x1, y2 - y1)

            nome = str(resultado.names[int(classe)]).lower()
            if nome in PESSOAS and conf >= c.conf_pessoa:
                pessoas.append((caixa, conf))
            elif nome in BAGAGENS and conf >= c.conf and id_ is not None:
                bagagens.append((id_, caixa, conf))
        return pessoas, bagagens


# ------------------------------------------------------------------------------------
# Bagagem e regra de abandono
# ------------------------------------------------------------------------------------

class Bagagem:
    """Uma bagagem lembrada entre frames, identificada pelo ID do tracker."""

    def __init__(self, id_):
        self.id = id_
        self.caixa = None               # (x, y, w, h)
        self.conf = 0.0                 # confiança da última detecção
        self.visto_em = 0.0             # tempo do vídeo da última detecção

        # Estacionária: a posição de referência e desde quando a bagagem está perto dela.
        self.ancora = None              # (x, y) do centro da caixa quando ela parou
        self.parada_desde = None

        # Abandono.
        self.acompanhada = False        # há uma pessoa por perto (na última checagem)
        self.distancia = None           # distância à pessoa mais próxima (para o debug)
        self.sozinha_desde = None       # tempo do vídeo em que a contagem começou (None: parada)
        self.interrompida_desde = None  # desde quando as condições deixaram de valer
        self.abandonada = False         # True é final: o alerta não muda mais
        self.abandonada_em = None

    def ver(self, caixa, conf, t_video, cfg):
        """Nova detecção: guarda a caixa e reinicia a espera se o centro se afastou da âncora."""
        self.caixa, self.conf, self.visto_em = caixa, conf, t_video
        x, y, w, h = caixa
        centro = (x + w / 2, y + h / 2)
        if (self.ancora is None
                or math.hypot(centro[0] - self.ancora[0], centro[1] - self.ancora[1])
                > cfg.stationary_tolerance):
            self.ancora, self.parada_desde = centro, t_video

    def verificar_abandono(self, pessoas, t_video, cfg):
        """Atualiza o cronômetro. Devolve True no instante em que a bagagem vira abandonada."""
        if self.abandonada:
            return False   # final: não muda mais

        distancias = [distancia_entre_caixas(self.caixa, caixa) for caixa, _ in pessoas]
        self.distancia = min(distancias) if distancias else None
        self.acompanhada = self.distancia is not None and self.distancia <= cfg.abandon_distance
        estacionaria = t_video - self.parada_desde >= cfg.stationary_time
        self._atualizar_cronometro(not self.acompanhada and estacionaria, t_video, cfg.abandon_grace)

        if self.sozinha_desde is not None and t_video - self.sozinha_desde >= cfg.time_to_abandon:
            self.abandonada, self.abandonada_em = True, t_video
            return True
        return False

    def _atualizar_cronometro(self, sozinha, t_video, tolerancia):
        """`sozinha`: nesta checagem, está sozinha e estacionária. A contagem só zera depois
        de `tolerancia` segundos seguidos sem cumprir as condições."""
        if sozinha:
            self.interrompida_desde = None
            if self.sozinha_desde is None:
                self.sozinha_desde = t_video
            return
        if self.interrompida_desde is None:
            self.interrompida_desde = t_video
        if t_video - self.interrompida_desde >= tolerancia:
            self.sozinha_desde = None

    def texto_e_cor(self):
        if self.abandonada:
            return TEXTO_ABANDONADA, COR_ABANDONADA
        if self.sozinha_desde is not None:
            return TEXTO_ESTACIONARIA, COR_BAGAGEM   # o cronômetro está contando
        if self.acompanhada:
            return TEXTO_ACOMPANHADA, COR_BAGAGEM
        return TEXTO_SOZINHA, COR_BAGAGEM


def analisar(detector, memoria, frame, t_video, cfg, alertas):
    """YOLO + tracker, memória das bagagens e regra de abandono, para um frame.

    `memoria` é {id: Bagagem}; `alertas` recebe (id, instante do alerta, sozinha desde).
    Devolve (pessoas, bagagens vistas agora).
    """
    pessoas, detectadas = detector.detectar(frame)

    presentes = []
    for id_, caixa, conf in detectadas:
        if id_ not in memoria:
            memoria[id_] = Bagagem(id_)
        memoria[id_].ver(caixa, conf, t_video, cfg)
        presentes.append(memoria[id_])

    # Esquece as não vistas há mais de missing_grace segundos (as abandonadas ficam).
    for id_ in [k for k, b in memoria.items()
                if not b.abandonada and t_video - b.visto_em > cfg.missing_grace]:
        del memoria[id_]

    for b in presentes:
        if b.verificar_abandono(pessoas, t_video, cfg):
            alertas.append((b.id, t_video, b.sozinha_desde))
    return pessoas, presentes


# ------------------------------------------------------------------------------------
# Desenho
# ------------------------------------------------------------------------------------

def escrever_linhas(imagem, caixa, linhas, cor):
    """Escreve as linhas debaixo da caixa; se não couber, acima dela."""
    x, y, w, h = caixa
    y_texto = y + h + 16
    if y_texto + 16 * (len(linhas) - 1) > imagem.shape[0] - 4:
        y_texto = max(16, y - 6 - 16 * (len(linhas) - 1))
    for k, linha in enumerate(linhas):
        cv2.putText(imagem, linha, (x, y_texto + 16 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, cor, 2, cv2.LINE_AA)


def desenhar_pessoa(imagem, caixa, conf, cfg):
    x, y, w, h = caixa
    cv2.rectangle(imagem, (x, y), (x + w, y + h), COR_PESSOA, 2)
    escrever_linhas(imagem, caixa, [TEXTO_PESSOA + (f" {conf:.2f}" if cfg.debug else "")], COR_PESSOA)


def desenhar_bagagem(imagem, b, t_video, cfg):
    x, y, w, h = b.caixa
    texto, cor = b.texto_e_cor()
    cv2.rectangle(imagem, (x, y), (x + w, y + h), cor, 3 if b.abandonada else 2)

    linhas = [texto]
    if b.sozinha_desde is not None:
        sozinha = t_video - b.sozinha_desde
        if b.abandonada:
            linhas.append(f"sozinha a {sozinha:.1f} s")
        else:
            linhas.append(f"sozinha {sozinha:.1f}/{cfg.time_to_abandon:g} s")
    if cfg.debug:
        if b.abandonada:
            linhas.append(f"#{b.id} congelada (alerta em {b.abandonada_em:.1f} s)")
        else:
            parada = t_video - b.parada_desde
            perto = f"{b.distancia:.0f} px" if b.distancia is not None else "sem pessoas"
            linhas.append(f"#{b.id} conf {b.conf:.2f} parada {parada:.1f} s pessoa a {perto}")
    escrever_linhas(imagem, b.caixa, linhas, cor)


def desenhar(frame, pessoas, presentes, memoria, t_video, cfg):
    """Desenha direto no frame. Uma abandonada que o YOLO não viu na última vez fica no
    último lugar visto."""
    for caixa, conf in pessoas:
        desenhar_pessoa(frame, caixa, conf, cfg)
    ids_presentes = {b.id for b in presentes}
    for b in memoria.values():
        if b.id in ids_presentes or b.abandonada:
            desenhar_bagagem(frame, b, t_video, cfg)


# ------------------------------------------------------------------------------------
# Vídeo, laço principal e relatório
# ------------------------------------------------------------------------------------

def abrir_video(video, cfg):
    """Devolve (leitor, escritor, fps do vídeo)."""
    leitor = cv2.VideoCapture(video)
    if not leitor.isOpened():
        sys.exit(f"Não foi possível abrir o vídeo: {video}")
    fps = leitor.get(cv2.CAP_PROP_FPS) or 30.0
    tamanho = (int(leitor.get(cv2.CAP_PROP_FRAME_WIDTH)), int(leitor.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    escritor = cv2.VideoWriter(cfg.saida, cv2.VideoWriter_fourcc(*"mp4v"), fps, tamanho)
    if not escritor.isOpened():
        sys.exit(f"Não foi possível criar o vídeo de saída: {cfg.saida}")
    return leitor, escritor, fps


def processar_video(video, cfg):
    """Lê, analisa, desenha e escreve cada frame. Devolve (frames, segundos, fps do vídeo, alertas)."""
    detector = Detector(cfg)
    leitor, escritor, fps_video = abrir_video(video, cfg)
    total = int(leitor.get(cv2.CAP_PROP_FRAME_COUNT))

    memoria, alertas = {}, []
    pessoas, presentes = [], []   # último resultado do YOLO; é o que se desenha nos frames sem YOLO
    indice = 0
    inicio = time.perf_counter()
    try:
        while True:
            ok, frame = leitor.read()
            if not ok:
                break
            t_video = indice / fps_video
            if indice % cfg.stride == 0:
                pessoas, presentes = analisar(detector, memoria, frame, t_video, cfg, alertas)
            desenhar(frame, pessoas, presentes, memoria, t_video, cfg)
            escritor.write(frame)
            indice += 1
            sys.stdout.write(f"\rframe {indice}/{total}")
            sys.stdout.flush()
    finally:
        leitor.release()
        escritor.release()
    return indice, time.perf_counter() - inicio, fps_video, alertas


def relatorio_final(indice, decorrido, fps_video, alertas, cfg):
    fps_medio = indice / decorrido
    print(f"Pronto: {indice} frames em {decorrido:.1f} s, salvos em {cfg.saida}")
    print(f"FPS médio: {fps_medio:.1f} (o vídeo tem {fps_video:.1f} fps: "
          f"{fps_medio / fps_video:.2f}x o tempo real)")
    print(f"Alertas de bagagem abandonada: {len(alertas)}")
    for id_, t_alerta, t_sozinha in alertas:
        print(f"  bagagem #{id_}: sozinha desde {t_sozinha:.1f} s, alerta em {t_alerta:.1f} s do vídeo")


def main():
    if len(sys.argv) != 2:
        sys.exit("Uso: python abordagem-1.py video.mp4")
    cfg = carregar_config()
    indice, decorrido, fps_video, alertas = processar_video(sys.argv[1], cfg)
    print()   # termina a linha de progresso
    if indice == 0:
        sys.exit("Nenhum frame foi processado.")
    relatorio_final(indice, decorrido, fps_video, alertas, cfg)


if __name__ == "__main__":
    main()
