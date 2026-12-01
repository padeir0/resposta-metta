# Abordagem 1: YOLO no quadro inteiro + ByteTrack nas pessoas

Detecta bagagem abandonada em vídeo de câmera fixa rodando o YOLO no quadro inteiro a cada `stride`
frames. As pessoas passam pelo ByteTrack (ID e trajetória). A bagagem é lembrada por **posição**.
Quem decide se ela foi abandonada é a mesma regra de tempo e distância da abordagem 2
(`ObjetoRastreado`, em `common.py`).

## Instalação e execução

```
pip install -r ../requirements.txt     # ou, da raiz do repositório: pip install -r requirements.txt
python setup-openvino.py               # uma vez: exporta yolo26s_openvino_model/ (imgsz 1024, o do JSON)
python abordagem-1.py ../input/sample.mp4
python abordagem-1.py ../input/sample.mp4 --set model=yolo26s.pt --set saida=output/teste.mp4
```

Todo o resto está em `abordagem-1.json`, ao lado do script. Todos os campos são opcionais; campo
desconhecido faz o programa parar. `--set chave=valor` sobrescreve um campo sem editar o JSON (o valor é
lido como JSON; se não for, vale como texto). Caminhos relativos valem a partir da pasta de onde o
programa é executado. A pasta de `saida` é criada se não existir.

## Configuração (`abordagem-1.json`)

| Campo | Padrão | O que faz |
|---|---|---|
| `saida` | `output/output.mp4` | Vídeo de saída. |
| `relatorio_json` | `null` | Se preenchido, grava o relatório (fps, execuções do YOLO, alertas, configuração) em JSON. |
| `model` | `yolo26s_openvino_model/` | Modelo do YOLO (`.pt` ou pasta OpenVINO; com OpenVINO o `imgsz` precisa ser o da exportação). |
| `tracker` | `bytetrack.yaml` | Configuração do ByteTrack das pessoas (só ByteTrack). |
| `imgsz` | `1024` | Tamanho com que o YOLO recebe o quadro. |
| `stride` | `3` | Roda o YOLO a cada N frames. Nos outros, desenha-se o último resultado. |
| `conf` | `0.10` | Confiança mínima para **continuar** lembrando uma bagagem. |
| `conf_nova_bagagem` | `0.25` | Confiança mínima para **começar** a lembrar uma bagagem. |
| `conf_pessoa` | `0.25` | Confiança mínima de uma pessoa. |
| `iou_bagagem` | `0.30` | IoU mínimo para a detecção ser a mesma bagagem lembrada. |
| `missing_grace` | `5.0` | Segundos sem ver a bagagem até esquecê-la (a abandonada nunca é esquecida). |
| `time_to_abandon` | `10.0` | Segundos sozinha e parada até virar abandonada. |
| `abandon_distance` | `50.0` | Distância máxima, em pixels, entre a bagagem e uma pessoa para ela contar como acompanhada. |
| `abandon_grace` | `1.0` | Segundos seguidos sem cumprir as condições para o cronômetro zerar. |
| `stationary_time` | `2.0` | Segundos parada para contar como estacionária. |
| `stationary_tolerance` | `15.0` | Quanto o centro da caixa pode se mexer, em pixels, e ainda contar como parado. |
| `mostrar_id` | `true` | Escreve o ID (`#12`) de pessoas e bagagens. |
| `trilha_segundos` | `3.0` | Trajetória dos últimos N segundos (linha no chão, na base da caixa). `0` desliga. |
| `debug` | `false` | Escreve confiança, tempo parada e distância à pessoa mais próxima. |

## Como funciona

1. **YOLO** no quadro inteiro devolve todas as detecções de pessoa e bagagem acima do menor limiar.
2. **Pessoas** (`conf_pessoa`) vão para o ByteTrack, chamado à mão (`BYTETracker` do `ultralytics`), que
   dá o ID e alimenta a trilha. A regra de abandono usa todas as pessoas detectadas, numeradas ou não.
3. **Bagagens** (`conf`) são ligadas às lembradas por IoU (`MemoriaIoU`, guloso, um para um). Uma
   detecção sem par só vira bagagem nova se tiver `conf_nova_bagagem`; uma com par continua a bagagem
   com qualquer confiança acima de `conf` (histerese).
4. **Regra de abandono**: a bagagem está *sozinha* se nenhuma pessoa está a até `abandon_distance` px
   (menor distância entre caixas, sem corrigir perspectiva) e *estacionária* se o centro ficou a até
   `stationary_tolerance` px da âncora por `stationary_time` s. Com as duas, o cronômetro conta; zera
   depois de `abandon_grace` s seguidos sem cumpri-las; em `time_to_abandon` s vira `abandonada`, estado
   final desenhado em vermelho até o fim do vídeo. O tempo é o do vídeo (frame / fps).
5. **Alertas duplicados.** O YOLO pode devolver a mesma mala em caixas que se sobrepõem, mas com IoU
   baixo demais para a ligação do passo 3; cada uma vira uma bagagem lembrada e geraria o seu alerta
   (foi o que aconteceu no `AVSS07_MEDIUM`). Quando uma bagagem vira alerta, as outras lembradas cuja
   caixa se sobrepõe à dela são descartadas, e uma detecção que se sobrepõe a uma bagagem já abandonada
   não gera bagagem nova.

## Por que a bagagem não usa o ID do tracker

A primeira versão usava o ID do `model.track()` como identidade da bagagem e não alertava no
`sample.mp4`. Medido na revisão, a mesma mochila, sem sair do lugar, recebeu os IDs 322 (até 70,8 s),
343 (de 74,6 a 79,6 s) e 386 (a partir de 83,7 s). Entre as aparições o YOLO ainda a via, com confiança
oscilando entre 0,10 e 0,6, mas as detecções fracas (0,10 a 0,17 entre 79,6 s e 83,7 s) não saíam do
tracker. Cada ID novo era uma `Bagagem` nova, com o cronômetro zerado, e nenhum durou 10 s sozinho. O
problema era a identidade, não a detecção.

Resultado depois da correção, no `sample.mp4` completo (`yolo26s` a 1024, `stride` 3): um
alerta, com a bagagem sozinha desde 69,0 s e o alerta em 79,0 s (velocidade: tabela do README
principal). Medido a partir das detecções do YOLO, o dono da mochila passa de 50 px de distância
em 69,0 s.

## Limitações

- Câmera fixa e distância em pixels, sem correção de perspectiva.
- Bagagem pequena ou parcialmente oculta tem confiança baixa e oscilante; `conf` baixo aceita mais
  falsos positivos, e `conf_nova_bagagem` alto atrasa o começo da contagem.
- IoU guloso: duas bagagens muito próximas podem trocar de identidade.
- A deduplicação é por sobreposição de caixas: uma bagagem diferente cuja caixa se sobreponha à de
  uma abandonada é descartada e não gera alerta.
- Uma pessoa que o YOLO deixa de detectar por mais de `abandon_grace` s perto da bagagem faz o
  cronômetro correr.
- O ByteTrack das pessoas só serve para ID e trilha; trocas de ID não afetam o alerta.
- Roda abaixo do tempo real em CPU (de 0,50x a 0,63x no Ryzen 5 5600GT; ver o README principal); a
  abordagem 2 é cerca de 5 a 8x mais rápida nesse hardware.
