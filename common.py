"""Código compartilhado pelas duas abordagens de detecção de bagagem abandonada.

Fica na raiz do repositório; `abordagem-1/abordagem-1.py` e `abordagem-2/abordagem-2.py`
o importam. O que está aqui não depende de como os objetos são detectados (YOLO no
quadro inteiro ou subtração de fundo + YOLO nas blobs), só do que vem depois:

- configuração em JSON (com `--set chave=valor` na linha de comando);
- geometria de caixas (x, y, w, h) e ligação de caixas entre frames por IoU;
- estado de um objeto rastreado (parado? sozinho? abandonado?) e seu cronômetro;
- trilhas (trajetórias) desenhadas no vídeo;
- leitura/escrita de vídeo, laço principal e relatório (texto e JSON).

Dependências: opencv-python, numpy.
"""
import json
import math
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Caixa = Tuple[int, int, int, int]   # (x, y, w, h), em pixels do vídeo original

PESSOAS = {"person", "people"}
BAGAGENS = {"backpack", "handbag", "suitcase", "luggage"}

# Cores (BGR).
COR_PESSOA = (0, 220, 0)         # verde
COR_BAGAGEM = (0, 165, 255)      # laranja
COR_ABANDONADA = (0, 0, 255)     # vermelho


# ------------------------------------------------------------------------------------
# Configuração (JSON) e linha de comando
# ------------------------------------------------------------------------------------

def adicionar_argumentos(parser):
    """Argumentos comuns às duas abordagens: o vídeo e as sobrescritas do JSON."""
    parser.add_argument("video", help="vídeo original")
    parser.add_argument("--set", dest="sobrescritas", action="append", default=[],
                        metavar="CHAVE=VALOR",
                        help="sobrescreve um campo do JSON de configuração, sem editá-lo "
                             "(repetível). O valor é lido como JSON; se não for JSON válido, "
                             "vale como texto. Ex.: --set saida=output/x.mp4 --set stride=2")


def interpretar_sobrescritas(itens: Sequence[str]) -> Dict[str, object]:
    resultado = {}
    for item in itens:
        chave, separador, valor = item.partition("=")
        if not separador or not chave:
            sys.exit(f"--set espera CHAVE=VALOR, recebi: {item!r}")
        try:
            resultado[chave] = json.loads(valor)
        except json.JSONDecodeError:
            resultado[chave] = valor
    return resultado


def carregar_config(classe, caminho: Path, sobrescritas: Sequence[str], validar: Callable):
    """Lê o JSON ao lado do script, aplica as sobrescritas e valida. Campo desconhecido
    (por exemplo, erro de digitação) para o programa em vez de ser ignorado."""
    try:
        with open(caminho, encoding="utf-8") as f:
            dados = json.load(f)
        dados.update(interpretar_sobrescritas(sobrescritas))
        cfg = classe(**dados)
    except (OSError, json.JSONDecodeError, TypeError) as erro:
        sys.exit(f"Configuração inválida ({caminho}): {erro}")
    validar(cfg)
    return cfg


def validar_abandono(cfg):
    """Validações dos campos que as duas abordagens têm em comum."""
    if cfg.time_to_abandon <= 0:
        sys.exit("time_to_abandon precisa ser positivo.")
    if min(cfg.abandon_distance, cfg.abandon_grace, cfg.stationary_time,
           cfg.stationary_tolerance, cfg.missing_grace, cfg.trilha_segundos) < 0:
        sys.exit("Tempos e distâncias não podem ser negativos.")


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


# ------------------------------------------------------------------------------------
# Um objeto lembrado entre frames: parado, sozinho, abandonado
# ------------------------------------------------------------------------------------

class ObjetoRastreado:
    """Caixa, tempo da última aparição e cronômetro de abandono.

    Estacionário: o centro da caixa ficou a no máximo `stationary_tolerance` pixels do
    ponto onde parou (`ancora`) por `stationary_time` segundos.
    Cronômetro: começa quando o objeto está sozinho E estacionário, só zera depois de
    `abandon_grace` segundos seguidos sem cumprir as condições e, ao chegar em
    `time_to_abandon` segundos, o objeto vira abandonado (estado final).
    Todo tempo é o do vídeo (frame / fps).
    """

    def __init__(self):
        self.caixa = None               # (x, y, w, h)
        self.visto_em = 0.0             # tempo do vídeo da última aparição

        self.ancora = None              # (x, y) do centro da caixa quando ela parou
        self.parada_desde = None        # tempo do vídeo em que parou

        self.sozinha_desde = None       # tempo do vídeo em que a contagem começou (None: parada)
        self.interrompida_desde = None  # desde quando as condições deixaram de valer
        self.abandonada = False         # True é final: o alerta não muda mais
        self.abandonada_em = None       # tempo do vídeo em que virou alerta

    def atualizar_parada(self, t_video, tolerancia):
        """Chamado a cada aparição, com a caixa já atualizada. Se o centro se afastou da
        âncora, a âncora passa a ser a nova posição e a espera recomeça."""
        x, y, w, h = self.caixa
        centro = (x + w / 2, y + h / 2)
        if (self.ancora is None
                or math.hypot(centro[0] - self.ancora[0], centro[1] - self.ancora[1]) > tolerancia):
            self.ancora = centro
            self.parada_desde = t_video

    def estacionaria(self, t_video, tempo):
        """True se está parado há pelo menos `tempo` segundos."""
        return self.parada_desde is not None and t_video - self.parada_desde >= tempo

    def atualizar_isolamento(self, sozinha, t_video, tolerancia):
        """`sozinha`: nesta checagem, está sozinho e estacionário. A contagem só zera depois
        de `tolerancia` segundos seguidos sem estar; uma interrupção mais curta é ignorada."""
        if sozinha:
            self.interrompida_desde = None
            if self.sozinha_desde is None:
                self.sozinha_desde = t_video
            return
        if self.interrompida_desde is None:
            self.interrompida_desde = t_video
        if t_video - self.interrompida_desde >= tolerancia:
            self.sozinha_desde = None

    def avaliar_abandono(self, sozinha, t_video, cfg):
        """Atualiza o cronômetro. Devolve True no instante em que vira abandonado."""
        self.atualizar_isolamento(sozinha, t_video, cfg.abandon_grace)
        if self.sozinha_desde is not None and t_video - self.sozinha_desde >= cfg.time_to_abandon:
            self.abandonada, self.abandonada_em = True, t_video
            return True
        return False


class MemoriaIoU:
    """Liga as caixas de cada frame aos objetos lembrados, por IoU (guloso, um para um).

    A identidade de um objeto é a posição dele: a caixa nova com maior IoU (no mínimo
    `iou_minimo`) com a última caixa do objeto continua o mesmo objeto, mesmo que o
    detector tenha ficado sem vê-lo por alguns frames. Sem par, nasce um objeto novo com ID
    novo. Um objeto não visto por mais de `esquecer_apos` segundos é esquecido; os
    abandonados nunca são esquecidos.
    """

    def __init__(self, fabrica: Callable[[], ObjetoRastreado], iou_minimo: float,
                 esquecer_apos: float, tolerancia_parada: float):
        self.fabrica = fabrica
        self.iou_minimo = iou_minimo
        self.esquecer_apos = esquecer_apos
        self.tolerancia_parada = tolerancia_parada
        self.objetos = {}      # id -> objeto
        self.proximo_id = 1

    def atualizar(self, caixas: Sequence[Caixa], t_video: float,
                  pode_criar: Optional[Sequence[bool]] = None):
        """Devolve [(posição da caixa em `caixas`, id, objeto)] dos objetos presentes.

        `pode_criar[i]` falso impede que a caixa i gere um objeto novo (ela ainda
        atualiza um objeto que já existe). Serve para exigir mais confiança para
        começar a lembrar algo do que para continuar a lembrá-lo.
        """
        pares = []
        for id_, o in self.objetos.items():
            for i, caixa in enumerate(caixas):
                valor = iou(o.caixa, caixa)
                if valor >= self.iou_minimo:
                    pares.append((valor, id_, i))
        pares.sort(reverse=True)

        id_da_caixa = {}
        ids_usados = set()
        for _, id_, i in pares:
            if id_ in ids_usados or i in id_da_caixa:
                continue
            ids_usados.add(id_)
            id_da_caixa[i] = id_

        presentes = []
        for i, caixa in enumerate(caixas):
            id_ = id_da_caixa.get(i)
            if id_ is None:
                if pode_criar is not None and not pode_criar[i]:
                    continue
                id_ = self.proximo_id
                self.proximo_id += 1
                self.objetos[id_] = self.fabrica()
            o = self.objetos[id_]
            o.caixa, o.visto_em = caixa, t_video
            o.atualizar_parada(t_video, self.tolerancia_parada)
            presentes.append((i, id_, o))

        for id_ in [k for k, o in self.objetos.items()
                    if not o.abandonada and t_video - o.visto_em > self.esquecer_apos]:
            del self.objetos[id_]
        return presentes

    def sobrepoe_abandonado(self, caixa: Caixa, exceto: Optional[ObjetoRastreado] = None) -> bool:
        """True se `caixa` se sobrepõe à caixa de algum objeto já abandonado (menos `exceto`)."""
        return any(o.abandonada and o is not exceto and iou(o.caixa, caixa) > 0
                   for o in self.objetos.values())

    def descartar_duplicatas(self, abandonado: ObjetoRastreado):
        """Esquece os objetos ainda não abandonados cuja caixa se sobrepõe à do `abandonado`.

        O detector pode devolver o mesmo objeto físico em caixas que se sobrepõem mas têm
        IoU baixo demais para a ligação; cada uma vira um objeto lembrado e, sem isto, cada
        uma geraria o seu próprio alerta.
        """
        for id_, o in list(self.objetos.items()):
            if o is not abandonado and not o.abandonada and iou(o.caixa, abandonado.caixa) > 0:
                del self.objetos[id_]


# ------------------------------------------------------------------------------------
# Desenho
# ------------------------------------------------------------------------------------

class Trilhas:
    """Trajetória recente de cada objeto, como uma linha no chão (ponto médio da base da
    caixa). Guarda `segundos` de histórico; 0 desativa."""

    def __init__(self, segundos: float):
        self.segundos = segundos
        self.pontos = {}   # chave -> deque[(t_video, (x, y))]

    def registrar(self, chave, t_video, caixa):
        if self.segundos <= 0:
            return
        x, y, w, h = caixa
        self.pontos.setdefault(chave, deque()).append((t_video, (int(x + w / 2), int(y + h))))

    def podar(self, t_video):
        for chave in list(self.pontos):
            fila = self.pontos[chave]
            while fila and t_video - fila[0][0] > self.segundos:
                fila.popleft()
            if not fila:
                del self.pontos[chave]

    def desenhar(self, imagem, chave, cor):
        fila = self.pontos.get(chave)
        if not fila or len(fila) < 2:
            return
        pontos = np.array([p for _, p in fila], dtype=np.int32)
        cv2.polylines(imagem, [pontos], False, cor, 2, cv2.LINE_AA)
        cv2.circle(imagem, (int(pontos[-1][0]), int(pontos[-1][1])), 3, cor, -1, cv2.LINE_AA)


def escrever_linhas(imagem, caixa, linhas, cor):
    """Escreve as linhas debaixo da caixa; se não couber, acima dela."""
    x, y, w, h = caixa
    y_texto = y + h + 16
    if y_texto + 16 * (len(linhas) - 1) > imagem.shape[0] - 4:
        y_texto = max(16, y - 6 - 16 * (len(linhas) - 1))
    for k, linha in enumerate(linhas):
        cv2.putText(imagem, linha, (x, y_texto + 16 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, cor, 2, cv2.LINE_AA)


# ------------------------------------------------------------------------------------
# Vídeo, laço principal e relatório
# ------------------------------------------------------------------------------------

def abrir_leitor(video):
    """Devolve (leitor, fps, largura, altura)."""
    leitor = cv2.VideoCapture(video)
    if not leitor.isOpened():
        sys.exit(f"Não foi possível abrir o vídeo: {video}")
    fps = leitor.get(cv2.CAP_PROP_FPS) or 30.0
    largura = int(leitor.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(leitor.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return leitor, fps, largura, altura


def abrir_escritor(saida, fps, largura, altura):
    """Cria a pasta do vídeo de saída, se ela não existir, e abre o arquivo (MP4, mp4v)."""
    Path(saida).parent.mkdir(parents=True, exist_ok=True)
    escritor = cv2.VideoWriter(saida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (largura, altura))
    if not escritor.isOpened():
        sys.exit(f"Não foi possível criar o vídeo de saída: {saida}")
    return escritor


def percorrer_video(leitor, escritor, fps, por_frame: Callable):
    """Lê cada frame, chama `por_frame(frame, indice, t_video)` (que analisa e desenha
    direto no frame) e grava o resultado. Devolve (frames, segundos de relógio)."""
    total = int(leitor.get(cv2.CAP_PROP_FRAME_COUNT))
    indice = 0
    inicio = time.perf_counter()
    try:
        while True:
            ok, frame = leitor.read()
            if not ok:
                break
            por_frame(frame, indice, indice / fps)
            escritor.write(frame)
            indice += 1
            sys.stdout.write(f"\rframe {indice}/{total}")
            sys.stdout.flush()
    finally:
        leitor.release()
        escritor.release()
    return indice, time.perf_counter() - inicio


@dataclass
class Alerta:
    id: int                  # ID do objeto na memória da abordagem
    t_alerta: float          # tempo do vídeo em que virou abandonado, em s
    sozinha_desde: float     # tempo do vídeo em que a contagem começou, em s
    caixa: Caixa             # onde estava (x, y, w, h)


def imprimir_relatorio(rotulo, frames, segundos, fps_video, saida, execucoes_yolo, alertas):
    fps_medio = frames / segundos
    print(f"Pronto: {frames} frames em {segundos:.1f} s, salvos em {saida}")
    print(f"FPS médio: {fps_medio:.1f} (o vídeo tem {fps_video:.1f} fps: "
          f"{fps_medio / fps_video:.2f}x o tempo real)")
    print(f"YOLO rodou {execucoes_yolo} vezes ({execucoes_yolo / frames:.2f} por frame)")
    print(f"Alertas de bagagem abandonada: {len(alertas)}")
    for a in alertas:
        print(f"  {rotulo} #{a.id}: sozinha desde {a.sozinha_desde:.1f} s, "
              f"alerta em {a.t_alerta:.1f} s do vídeo")


def salvar_relatorio_json(caminho, abordagem, video, saida, frames, segundos, fps_video,
                          execucoes_yolo, alertas: List[Alerta], cfg):
    """Relatório legível por máquina (JSON), para comparar execuções sem ler os logs."""
    dados = {
        "abordagem": abordagem,
        "video": str(video),
        "saida": str(saida),
        "frames": frames,
        "segundos": segundos,
        "fps_video": fps_video,
        "fps_medio": frames / segundos,
        "execucoes_yolo": execucoes_yolo,
        "alertas": [asdict(a) for a in alertas],
        "config": asdict(cfg),
    }
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, indent=2, ensure_ascii=False)
