#!/usr/bin/env python3
"""Abordagem 1, só YOLO no quadro inteiro.

O YOLO roda no quadro inteiro a cada `stride` frames. As pessoas passam pelo ByteTrack,
que dá a cada uma um ID e permite desenhar a trajetória. A bagagem NÃO usa o ID do
tracker: a identidade dela é a posição (IoU com a última caixa lembrada, em
`common.MemoriaIoU`). Motivo: uma mochila parada tem confiança baixa e oscilante no
YOLO, o tracker descarta as detecções fracas e, ao vê-la de novo, dá outro ID, o que
zerava o cronômetro de abandono.
Começar a lembrar uma bagagem exige `conf_nova_bagagem`; continuar a lembrá-la
exige só `conf` (histerese de confiança).

Uma bagagem está sozinha quando nenhuma pessoa está a no máximo `abandon_distance`
pixels dela (menor distância entre as caixas) e estacionária quando o centro da caixa
ficou a no máximo `stationary_tolerance` pixels do ponto onde parou por
`stationary_time` segundos; o cronômetro começa quando as duas condições valem
juntas, só zera depois de `abandon_grace` segundos seguidos sem cumpri-las e, ao
chegar em `time_to_abandon` segundos, a bagagem vira abandonada, estado final que
fica desenhado até o fim do vídeo. O tempo é sempre o do vídeo (frame / fps), e uma
bagagem não vista por mais de `missing_grace` segundos é esquecida.

Alertas duplicados: o YOLO pode devolver a mesma mala em caixas que se sobrepõem mas têm
IoU baixo demais para serem ligadas (cada uma vira uma bagagem lembrada). Quando uma delas
vira alerta, as outras que se sobrepõem a ela são descartadas, e uma detecção que se
sobrepõe a uma bagagem já abandonada não gera bagagem nova.

O único argumento obrigatório é o vídeo; todo o resto vem do arquivo
abordagem-1.json, ao lado do script (campos da classe Config, todos opcionais), e
pode ser sobrescrito com --set chave=valor.
Uso: python abordagem-1.py video.mp4 [--set chave=valor ...]
Dependências: ver requirements.txt, na raiz do repositório. Detalhes em readme.md.
"""
import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # common.py, na raiz

import cv2
from ultralytics import YOLO

from common import (BAGAGENS, COR_ABANDONADA, COR_BAGAGEM, COR_PESSOA, PESSOAS, Alerta,
                    MemoriaIoU, ObjetoRastreado, Trilhas, abrir_escritor, abrir_leitor,
                    adicionar_argumentos, carregar_config, distancia_entre_caixas,
                    escrever_linhas, imprimir_relatorio, percorrer_video,
                    salvar_relatorio_json, validar_abandono)

CONFIG = Path(__file__).with_suffix(".json")   # abordagem-1.json, ao lado do script

# Textos desenhados (sem acento).
TEXTO_PESSOA = "pessoa"
TEXTO_ACOMPANHADA = "bagagem acompanhada"
TEXTO_SOZINHA = "bagagem sozinha"
TEXTO_ESTACIONARIA = "bagagem estacionaria"   # o cronômetro começou a contar
TEXTO_ABANDONADA = "bagagem abandonada"

# ------------------------------------------------------------------------------------
# Configuração (JSON)
# ------------------------------------------------------------------------------------

@dataclass
class Config:
    saida: str = "output/output.mp4"        # vídeo de saída (a pasta é criada se faltar)
    relatorio_json: Optional[str] = None    # se preenchido, grava o relatório em JSON
    model: str = "yolo26s_openvino_model/"  # modelo do YOLO (.pt ou pasta OpenVINO)
    tracker: str = "bytetrack.yaml"      # tracker das pessoas (só ByteTrack)
    imgsz: int = 1024                    # tamanho com que o YOLO recebe o quadro
    stride: int = 3                      # roda o YOLO a cada N frames
    conf: float = 0.10                   # confiança mínima para aceitar uma bagagem já lembrada
    conf_nova_bagagem: float = 0.25      # confiança mínima para começar a lembrar uma bagagem
    conf_pessoa: float = 0.25            # confiança mínima para aceitar uma pessoa
    iou_bagagem: float = 0.30            # IoU mínimo para ser a mesma bagagem do frame anterior
    missing_grace: float = 5.0           # segundos sem ver a bagagem até esquecê-la
    time_to_abandon: float = 10.0        # segundos sozinha e parada até virar abandonada
    abandon_distance: float = 50.0       # px: pessoa mais perto que isso = acompanhada
    abandon_grace: float = 1.0           # segundos seguidos sem cumprir as condições para zerar o cronômetro
    stationary_time: float = 2.0         # segundos parada para contar como estacionária
    stationary_tolerance: float = 15.0   # px que o centro pode se mexer e ainda contar como parado
    mostrar_id: bool = True              # escreve o ID de pessoas e bagagens no vídeo
    trilha_segundos: float = 3.0         # segundos de trajetória desenhados (0 desliga)
    debug: bool = False                  # mostra confiança, tempo parada e distância à pessoa


def validar(cfg):
    if cfg.stride < 1:
        sys.exit("stride precisa ser pelo menos 1.")
    if not (0 < cfg.conf <= 1 and 0 < cfg.conf_pessoa <= 1 and 0 < cfg.conf_nova_bagagem <= 1):
        sys.exit("conf, conf_nova_bagagem e conf_pessoa precisam estar entre 0 (exclusivo) e 1.")
    if not 0 < cfg.iou_bagagem <= 1:
        sys.exit("iou_bagagem precisa estar entre 0 (exclusivo) e 1.")
    validar_abandono(cfg)


# ------------------------------------------------------------------------------------
# Detecção: YOLO + ByteTrack (só para as pessoas)
# ------------------------------------------------------------------------------------

def criar_bytetrack(nome):
    """O mesmo ByteTrack que o `model.track()` do ultralytics usa, mas chamado à mão:
    assim o YOLO devolve TODAS as detecções (inclusive as fracas, de que a bagagem
    precisa) e o tracker só vê as pessoas."""
    try:
        from ultralytics.trackers import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml
        try:
            from ultralytics.utils import YAML
            carregar_yaml = YAML.load
        except ImportError:   # ultralytics mais antigo
            from ultralytics.utils import yaml_load as carregar_yaml
    except ImportError as erro:
        sys.exit(f"Esta versão do ultralytics não tem a API de tracker usada aqui: {erro}")
    args = IterableSimpleNamespace(**carregar_yaml(check_yaml(nome)))
    if args.tracker_type != "bytetrack":
        sys.exit(f"tracker {nome}: só o ByteTrack é suportado (tracker_type = {args.tracker_type}).")
    return BYTETracker(args)


class Detector:
    """Quadro -> (pessoas, bagagens), com as caixas em pixels originais (x, y, w, h).

    pessoas  = [(id do ByteTrack ou None, caixa, conf)]; todas as detecções com
               conf >= conf_pessoa, numeradas ou não.
    bagagens = [(caixa, conf)]; todas com conf >= conf, sem ID (a identidade é da memória).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.execucoes = 0
        self.modelo = YOLO(cfg.model, task="detect")
        nomes = self.modelo.names
        if isinstance(nomes, list):
            nomes = dict(enumerate(nomes))
        self.classes = [i for i, n in nomes.items() if str(n).lower() in PESSOAS | BAGAGENS]
        if not self.classes:
            sys.exit(f"O modelo não tem classes de pessoa ou bagagem. Classes dele: {nomes}")
        self.tracker = criar_bytetrack(cfg.tracker)

    def detectar(self, frame):
        c = self.cfg
        altura, largura = frame.shape[:2]
        # A chamada usa o menor dos dois limiares; cada classe é filtrada pelo seu.
        resultado = self.modelo.predict(frame, imgsz=c.imgsz, conf=min(c.conf, c.conf_pessoa),
                                        classes=self.classes, verbose=False)[0]
        self.execucoes += 1
        caixas = resultado.boxes

        indices_pessoas, pessoas_caixas, bagagens = [], [], []
        for k, ((x1, y1, x2, y2), classe, conf) in enumerate(zip(
                caixas.xyxy.tolist(), caixas.cls.tolist(), caixas.conf.tolist())):
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(largura, math.ceil(x2)), min(altura, math.ceil(y2))
            if x2 <= x1 or y2 <= y1:
                continue
            caixa = (x1, y1, x2 - x1, y2 - y1)

            nome = str(resultado.names[int(classe)]).lower()
            if nome in PESSOAS and conf >= c.conf_pessoa:
                indices_pessoas.append(k)
                pessoas_caixas.append((caixa, conf))
            elif nome in BAGAGENS and conf >= c.conf:
                bagagens.append((caixa, conf))

        # Só as pessoas vão ao tracker. Cada linha devolvida é
        # [x1, y1, x2, y2, id, score, cls, índice na entrada].
        ids = {}
        for linha in self.tracker.update(caixas[indices_pessoas].cpu().numpy(), frame):
            ids[int(linha[7])] = int(linha[4])
        pessoas = [(ids.get(j), caixa, conf) for j, (caixa, conf) in enumerate(pessoas_caixas)]
        return pessoas, bagagens


# ------------------------------------------------------------------------------------
# Bagagem e regra de abandono
# ------------------------------------------------------------------------------------

class Bagagem(ObjetoRastreado):
    """Uma bagagem lembrada entre frames. O ID vem da memória (posição), não do tracker."""

    def __init__(self):
        super().__init__()
        self.id = None
        self.conf = 0.0                 # confiança da última detecção
        self.acompanhada = False        # há uma pessoa por perto (na última checagem)
        self.distancia = None           # distância à pessoa mais próxima (para o debug)

    def verificar_abandono(self, pessoas, t_video, cfg):
        """Atualiza o cronômetro. Devolve True no instante em que a bagagem vira abandonada."""
        if self.abandonada:
            return False   # final: não muda mais

        distancias = [distancia_entre_caixas(self.caixa, caixa) for _, caixa, _ in pessoas]
        self.distancia = min(distancias) if distancias else None
        self.acompanhada = self.distancia is not None and self.distancia <= cfg.abandon_distance
        sozinha = not self.acompanhada and self.estacionaria(t_video, cfg.stationary_time)
        return self.avaliar_abandono(sozinha, t_video, cfg)

    def texto_e_cor(self):
        if self.abandonada:
            return TEXTO_ABANDONADA, COR_ABANDONADA
        if self.sozinha_desde is not None:
            return TEXTO_ESTACIONARIA, COR_BAGAGEM   # o cronômetro está contando
        if self.acompanhada:
            return TEXTO_ACOMPANHADA, COR_BAGAGEM
        return TEXTO_SOZINHA, COR_BAGAGEM


def analisar(detector, memoria, trilhas, frame, t_video, cfg, alertas):
    """YOLO + ByteTrack, memória das bagagens e regra de abandono, para um frame.

    `memoria` é uma MemoriaIoU de Bagagem; `alertas` recebe um Alerta por bagagem nova
    abandonada (sem duplicatas: ver o topo do arquivo). Devolve (pessoas, bagagens vistas agora).
    """
    pessoas, deteccoes = detector.detectar(frame)

    achados = memoria.atualizar(
        [caixa for caixa, _ in deteccoes], t_video,
        [conf >= cfg.conf_nova_bagagem and not memoria.sobrepoe_abandonado(caixa)
         for caixa, conf in deteccoes])
    presentes = []
    for i, id_, b in achados:
        b.id, b.conf = id_, deteccoes[i][1]
        presentes.append(b)

    for id_, caixa, _ in pessoas:
        if id_ is not None:
            trilhas.registrar(("pessoa", id_), t_video, caixa)
    for b in presentes:
        trilhas.registrar(("bagagem", b.id), t_video, b.caixa)

    for b in presentes:
        if memoria.objetos.get(b.id) is not b:
            continue   # descartada como duplicata de uma bagagem que acabou de virar alerta
        if not b.verificar_abandono(pessoas, t_video, cfg):
            continue
        if memoria.sobrepoe_abandonado(b.caixa, exceto=b):
            del memoria.objetos[b.id]   # a mesma bagagem de um alerta anterior: sem alerta novo
            continue
        alertas.append(Alerta(b.id, t_video, b.sozinha_desde, b.caixa))
        memoria.descartar_duplicatas(b)
    return pessoas, presentes


# ------------------------------------------------------------------------------------
# Desenho
# ------------------------------------------------------------------------------------

def desenhar_pessoa(imagem, id_, caixa, conf, cfg):
    x, y, w, h = caixa
    cv2.rectangle(imagem, (x, y), (x + w, y + h), COR_PESSOA, 2)
    texto = TEXTO_PESSOA
    if cfg.mostrar_id and id_ is not None:
        texto += f" #{id_}"
    if cfg.debug:
        texto += f" {conf:.2f}"
    escrever_linhas(imagem, caixa, [texto], COR_PESSOA)


def desenhar_bagagem(imagem, b, t_video, cfg):
    x, y, w, h = b.caixa
    texto, cor = b.texto_e_cor()
    cv2.rectangle(imagem, (x, y), (x + w, y + h), cor, 3 if b.abandonada else 2)

    linhas = [(f"#{b.id} " if cfg.mostrar_id else "") + texto]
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


def desenhar(frame, pessoas, presentes, memoria, trilhas, t_video, cfg):
    """Desenha direto no frame: trilhas, caixas e textos. Uma abandonada que o YOLO não
    viu na última vez fica no último lugar visto."""
    trilhas.podar(t_video)
    for id_, caixa, conf in pessoas:
        if id_ is not None:
            trilhas.desenhar(frame, ("pessoa", id_), COR_PESSOA)
        desenhar_pessoa(frame, id_, caixa, conf, cfg)
    ids_presentes = {b.id for b in presentes}
    for id_, b in memoria.objetos.items():
        if id_ in ids_presentes or b.abandonada:
            if not b.abandonada:
                trilhas.desenhar(frame, ("bagagem", id_), COR_BAGAGEM)
            desenhar_bagagem(frame, b, t_video, cfg)


# ------------------------------------------------------------------------------------
# Vídeo, laço principal e relatório
# ------------------------------------------------------------------------------------

def processar_video(video, cfg):
    """Lê, analisa, desenha e escreve cada frame.
    Devolve (frames, segundos, fps do vídeo, execuções do YOLO, alertas)."""
    detector = Detector(cfg)
    leitor, fps_video, largura, altura = abrir_leitor(video)
    escritor = abrir_escritor(cfg.saida, fps_video, largura, altura)

    memoria = MemoriaIoU(Bagagem, cfg.iou_bagagem, cfg.missing_grace, cfg.stationary_tolerance)
    trilhas = Trilhas(cfg.trilha_segundos)
    alertas = []
    ultimo = {"pessoas": [], "presentes": []}   # último resultado do YOLO; é o que se desenha nos frames sem YOLO

    def por_frame(frame, indice, t_video):
        if indice % cfg.stride == 0:
            ultimo["pessoas"], ultimo["presentes"] = analisar(
                detector, memoria, trilhas, frame, t_video, cfg, alertas)
        desenhar(frame, ultimo["pessoas"], ultimo["presentes"], memoria, trilhas, t_video, cfg)

    frames, segundos = percorrer_video(leitor, escritor, fps_video, por_frame)
    return frames, segundos, fps_video, detector.execucoes, alertas


def main():
    parser = argparse.ArgumentParser(
        description="Abandono de bagagem: YOLO no quadro inteiro + ByteTrack nas pessoas. "
                    f"Configuração em {CONFIG.name}.")
    adicionar_argumentos(parser)
    args = parser.parse_args()
    cfg = carregar_config(Config, CONFIG, args.sobrescritas, validar)

    frames, segundos, fps_video, execucoes, alertas = processar_video(args.video, cfg)
    print()   # termina a linha de progresso
    if frames == 0:
        sys.exit("Nenhum frame foi processado.")
    imprimir_relatorio("bagagem", frames, segundos, fps_video, cfg.saida, execucoes, alertas)
    if cfg.relatorio_json:
        salvar_relatorio_json(cfg.relatorio_json, "abordagem-1", args.video, cfg.saida, frames,
                              segundos, fps_video, execucoes, alertas, cfg)


if __name__ == "__main__":
    main()
