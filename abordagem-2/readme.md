# Abordagem 2: subtração de fundo + YOLO

Detecta bagagem abandonada em um vídeo de câmera fixa. Em vez de rodar o YOLO no quadro inteiro,
o programa primeiro descobre **o que mudou em relação ao fundo** (as *blobs*) e só pergunta ao YOLO
o que há dentro de cada uma. Quem decide se uma bagagem foi abandonada é uma regra de tempo e distância.

## Resumo do fluxo

```
video.mp4 ──► 1. FUNDO ──► 2. A CADA FRAME ──────────────────────────────► 3. RELATÓRIO
              (mediana     a) blobs = quadro − fundo (YCrCb)
              de um trecho b) liga cada blob à do frame anterior (IoU)
              sem ninguém  c) YOLO no recorte da blob, de tempos em tempos → votos
              ou PNG       d) regra de abandono (sozinha + parada + tempo)
              pronto)      e) desenha e grava o frame
```

Se `--background` for passado, o programa executa só o passo 1 e termina.

## Instalação e dependências

- Python 3.8 ou mais novo.
- Bibliotecas (a partir da raiz do repositório; o `ultralytics` já traz o `torch`):

```
pip install -r requirements.txt
```

- O `abordagem-2.py` importa `common.py`, que fica na raiz do repositório (código que as duas
  abordagens compartilham: configuração, IoU, cronômetro de abandono, trilhas, vídeo e relatório).
- O modelo (`model` no JSON) é um `.pt` do YOLO ou uma pasta OpenVINO. O `abordagem-2.json` entregue
  aponta para `yolo26n_openvino_model/`, que **não** está no repositório (`.gitignore`): gere-a uma vez
  com `python setup-openvino.py`, que exporta com `imgsz=192`, o mesmo valor do JSON (com OpenVINO, o
  `imgsz` da exportação e o do JSON precisam ser iguais). Sem OpenVINO, use `--set model=yolo26n.pt`:
  o `ultralytics` baixa os pesos oficiais na primeira execução.
- O vídeo de saída é gravado em MP4 (codec `mp4v`).

## Como rodar

```
python abordagem-2.py ../input/sample.mp4                # gera o fundo (ou usa o do JSON) e processa o vídeo
python abordagem-2.py ../input/sample.mp4 --background   # só gera o PNG do fundo e termina
python abordagem-2.py ../input/sample.mp4 --set saida=output/teste.mp4 --set limiar_y=30
```

O **único argumento obrigatório** é o caminho do vídeo (mais `--background`). Todo o resto está em
`abordagem-2.json`, que precisa estar **na mesma pasta do script** e ter o mesmo nome dele
(`abordagem-2.py` → `abordagem-2.json`). Todos os campos são opcionais; o que faltar usa o padrão da tabela
abaixo. Um campo desconhecido (por exemplo, um erro de digitação) faz o programa parar com uma
mensagem, em vez de ser ignorado. `--set chave=valor` (repetível) sobrescreve um campo sem editar o
JSON; o valor é lido como JSON (`--set fundo=null`, `--set mascara=false`) e, se não for JSON válido,
vale como texto. Caminhos relativos (`saida`, `fundo`, `model`...) são relativos à pasta de onde o
programa é executado: rode de dentro de `abordagem-2/`.

A pasta do `saida` (e a do `fundo_saida` e do `relatorio_json`) é criada se não existir.

O vídeo do desafio é o `sample.mp4` completo (100,7 s). O `sample-cutted.mp4` é só o trecho de
42,9 s a 72,7 s: nele o dono da mochila se afasta por volta de 69 s e o vídeo acaba 3,7 s depois, menos
que o `time_to_abandon` (10 s), então não há como emitir alerta nele.

## Configuração (`abordagem-2.json`)

### Saída

| Campo | Padrão | O que faz |
|---|---|---|
| `saida` | `output/blobs.mp4` | Vídeo de saída com as caixas e os alertas. |
| `relatorio_json` | `null` | Se preenchido, grava o relatório (fps, execuções do YOLO, alertas com caixa e tempos, configuração usada) neste JSON. É o que `comparacao/comparar.py` lê. |

### Fundo

| Campo | Padrão | O que faz |
|---|---|---|
| `fundo` | `null` | Caminho de um PNG de fundo já pronto. Se preenchido, ele é usado e nenhum fundo é gerado. |
| `fundo_saida` | `background.png` | Onde o fundo gerado é salvo. |
| `fundo_inicio` | `0.0` | Segundo do vídeo em que o trecho **sem ninguém** começa. |
| `fundo_segundos` | `0.5` | Duração desse trecho, em segundos. |
| `fundo_passo` | `1` | Usa 1 quadro a cada N do trecho. |
| `blur` | `5` | Tamanho (ímpar) do blur gaussiano, aplicado ao fundo ao gerá-lo **e** a cada quadro na hora de comparar. |

### Máscara (o que mudou em relação ao fundo)

| Campo | Padrão | O que faz |
|---|---|---|
| `scale` | `0.5` | Escala da imagem em que a máscara é calculada, de 0 (exclusivo) a 1. Com 1 usa a resolução original. |
| `limiar_y` | `25` | Diferença mínima de luminância, \|ΔY\|, de 0 a 255. |
| `limiar_cbcr` | `30` | Diferença mínima de cor, \|ΔCr\| + \|ΔCb\|, de 0 a 254. |
| `mascara` | `false` | Pinta no vídeo os pixels que passaram em cada limiar (azul: só Y; magenta: só CbCr; branco: os dois). Serve para ajustar os limiares olhando o vídeo. |

### Blobs (em pixels da resolução **original**, mesmo com `scale` < 1)

| Campo | Padrão | O que faz |
|---|---|---|
| `area_min` | `400` | Área mínima da blob já junta. Blobs menores são descartadas. |
| `kernel` | `5` | Tamanho do kernel da morfologia (abertura e fechamento da máscara). |
| `join_distance` | `10.0` (o `abordagem-2.json` usa `20.0`) | Pedaços de máscara mais perto que isso viram uma blob só (por exemplo, uma pessoa dividida por uma grade). |
| `blob_padding` | `0.1` | Margem extra do recorte enviado ao YOLO, como fração do tamanho da blob. |
| `iou_threshold` | `0.30` | IoU mínimo para ligar uma blob do frame atual a uma já lembrada. |
| `missing_grace` | `2.0` | Segundos sem ver uma blob até esquecê-la (o cronômetro dela se perde). |

### YOLO e votos

| Campo | Padrão | O que faz |
|---|---|---|
| `model` | `yolo26n.pt` | Modelo do YOLO (`.pt` ou pasta OpenVINO). |
| `conf` | `0.10` | Confiança mínima para aceitar uma detecção. |
| `imgsz` | `192` | Tamanho com que o YOLO recebe cada recorte. Com OpenVINO, precisa ser igual ao da exportação. |
| `unid_stride` | `5` | Frames entre execuções do YOLO numa blob **não identificada**. |
| `id_stride` | `10` | Frames entre execuções do YOLO numa blob **identificada**. |
| `min_votes` | `0.4` | Fração das execuções da janela em que um rótulo precisa aparecer para valer. |
| `vote_window` | `10` | Quantas execuções recentes do YOLO entram na votação. |

### Abandono

| Campo | Padrão | O que faz |
|---|---|---|
| `time_to_abandon` | `10.0` | Segundos sozinha e parada até virar abandonada. |
| `abandon_distance` | `50.0` | Distância máxima, em pixels, entre a bagagem e um indivíduo ou grupo para ela contar como acompanhada. |
| `abandon_grace` | `1.0` | Segundos seguidos sem cumprir as condições para o cronômetro zerar. Com 0, vale o critério literal. |
| `stationary_time` | `2.0` | Segundos parada para contar como estacionária. |
| `stationary_tolerance` | `15.0` | Quanto o centro da caixa pode se mexer, em pixels, e ainda contar como parado. |

### Visualização e depuração

| Campo | Padrão | O que faz |
|---|---|---|
| `mostrar_id` | `true` | Escreve o ID da blob (`#12`) antes do rótulo. |
| `trilha_segundos` | `3.0` | Desenha a trajetória dos últimos N segundos de cada blob (linha no chão, do ponto médio da base da caixa, na cor do rótulo). `0` desliga. |
| `debug` | `false` | Escreve sob cada blob os votos da janela, em quantos frames o YOLO volta e há quanto tempo ela está parada. |

## Passo 1: o fundo

O fundo é uma imagem em cor do cenário **sem ninguém**. Ele é calculado assim:

1. Pula até `fundo_inicio` segundos.
2. Percorre `fundo_segundos` segundos, guardando 1 quadro a cada `fundo_passo`.
3. Calcula a **mediana** de cada pixel em cada canal (B, G, R) entre os quadros guardados.
4. Aplica o blur gaussiano (`blur`) e salva o PNG em `fundo_saida`.

Pontos importantes:

- **Mediana, não média.** A média deixa "fantasmas" de quem passou pelo trecho; a mediana descarta
  quem aparece em menos da metade dos quadros usados. Ainda assim, quem fica parado na maior parte do
  trecho entra no fundo, então escolha um trecho realmente vazio.
- **Memória.** A mediana precisa de todos os quadros ao mesmo tempo. Cada quadro 720x576 ocupa cerca de
  1,2 MB; com 5 s a 25 fps e `fundo_passo` 5 são 25 quadros, uns 30 MB. Aumente o `fundo_passo` se o
  trecho for longo ou a resolução alta.
- **O blur do PNG é o do momento em que ele foi gerado.** O `blur` do JSON também é aplicado a cada
  quadro; os dois precisam ser iguais. Se mudar o `blur`, gere o fundo de novo.
- **Mesma resolução.** O fundo precisa ter o tamanho do vídeo; senão o programa para com uma mensagem.
- **Quando o fundo é gerado.** Se `fundo` for `null`, o fundo é gerado antes da inferência (e salvo em
  `fundo_saida`, para você reutilizar). Se `fundo` apontar para um PNG, ele é usado e nada é gerado.
  Com `--background`, o fundo é **sempre** gerado (mesmo que `fundo` esteja preenchido), e o programa
  termina sem carregar o YOLO.

## Passo 2: o que acontece em cada frame

### a) Blobs

Quadro e fundo passam pelos mesmos filtros (blur, redução por `scale` e conversão para YCrCb). Um pixel
é considerado "mudou" quando muda o bastante em **qualquer uma** das duas partes:

```
|ΔY| > limiar_y        ou        |ΔCr| + |ΔCb| > limiar_cbcr
```

- Y é a luminância (o brilho). Cr e Cb são a cor sem o brilho: um objeto com brilho parecido com o do
  chão, mas de outra cor, só aparece na parte de cor.
- A máscara passa por abertura e fechamento morfológicos (`kernel`), os pedaços conectados viram caixas,
  os pedaços a menos de `join_distance` pixels se fundem numa blob só e blobs com área menor que
  `area_min` são descartadas. Cada blob ganha uma versão com margem (`blob_padding`), que é o recorte
  enviado ao YOLO.

### b) Ligação entre frames

Cada blob do frame é ligada à blob lembrada de maior IoU (no mínimo `iou_threshold`), de forma gulosa e
uma para uma. Sem par, nasce uma blob nova com um ID novo. Uma blob não vista por mais de
`missing_grace` segundos é esquecida. As abandonadas nunca são esquecidas.

### c) Votos do YOLO

- Cada blob guarda os votos das últimas `vote_window` execuções do YOLO sobre o recorte dela.
- Em cada execução só contam as detecções cujo **centro** está dentro da blob (sem a margem). Isso
  gera de 0 a 2 votos: `pessoa` (exatamente 1 pessoa), `grupo` (2 ou mais) e `bagagem` (pelo menos 1).
- Um rótulo é válido quando aparece em pelo menos `min_votes` das execuções da janela.
- O YOLO não roda em todo frame: numa blob não identificada roda a cada `unid_stride` frames, numa
  identificada a cada `id_stride`. Uma blob nova roda o YOLO no frame em que nasce.
- Texto desenhado: `analisando` (o YOLO ainda não votou), `nao identificado`, `individuo`,
  `individuo com bagagem`, `grupo`, `grupo com bagagem` e `bagagem`.

### d) Regra de abandono

- **Sozinha.** Uma blob cujo rótulo válido é só `bagagem` está sozinha quando nenhuma blob `individuo` ou
  `grupo` (com ou sem bagagem) está a no máximo `abandon_distance` pixels dela. A distância é a menor
  distância entre as caixas, em pixels originais, sem corrigir perspectiva. Blobs `nao identificado` e
  `analisando` não contam como acompanhantes.
- **Estacionária.** O centro da caixa não pode se afastar mais que `stationary_tolerance` pixels do ponto
  onde ela parou, por `stationary_time` segundos. Se passar disso, o ponto de referência vira a nova
  posição e a espera recomeça.
- **Cronômetro.** Começa quando a blob é só bagagem, está sozinha **e** está estacionária; é aí que o
  texto passa a `bagagem estacionaria`. Ao chegar em `time_to_abandon` segundos, vira `bagagem
  abandonada`. O tempo é o do vídeo (frame / fps), não o do relógio.
- **Tolerância.** Se uma condição falhar, o cronômetro só zera depois de `abandon_grace` segundos
  seguidos assim.
- **Abandonada é final.** Não passa mais pelo YOLO, não muda mais e fica desenhada em vermelho até o fim
  do vídeo, no último lugar visto, mesmo se a blob deixar de ser detectada. É um aviso para um operador
  conferir.

## Passo 3: saída

Vídeo (`saida`): o ID de cada blob (`mostrar_id`), a trajetória recente dela (`trilha_segundos`), caixas coloridas por rótulo (verde: pessoas; laranja: bagagem; amarelo: os dois; cinza:
sem rótulo; vermelho: abandonada) e o recorte do YOLO em ciano. Uma bagagem em contagem mostra
`bagagem estacionaria` e `sozinha X/T s`; uma abandonada mostra `bagagem abandonada` e `sozinha ha X s`.

Durante o processamento aparece só um contador `frame i/total`. No final, o relatório:

```
Pronto: 3021 frames em 35.6 s, salvos em output/blobs.mp4
FPS médio: 84.9 (o vídeo tem 30.0 fps: 2.83x o tempo real)
YOLO rodou 660 vezes (0.22 por frame)
Alertas de bagagem abandonada: 1
  blob #94: sozinha desde 70.8 s, alerta em 80.8 s do vídeo
```

(Saída real no `sample.mp4` completo, numa máquina de 2 vCPUs; o fps depende da máquina.)

"YOLO rodou N vezes" conta cada execução no recorte de uma blob. Uma execução é bem mais barata que
rodar o YOLO no quadro inteiro, mas pode haver várias por frame (uma por blob).

## Dicas de ajuste

- Muitos falsos alarmes de blob (reflexos, sombras): use `mascara: true`, olhe o vídeo e suba
  `limiar_y` ou `limiar_cbcr`.
- A bagagem some do YOLO quando fica parada: o fundo e a regra de tempo continuam enxergando a blob;
  o que pode faltar é o voto `bagagem`. Aumente a `vote_window` ou baixe `min_votes` para o rótulo
  resistir a falhas isoladas, ou baixe `unid_stride` para votar mais vezes.
- Pessoa dividida em pedaços (grade, bancos): aumente `join_distance`.
- Para entender por que uma blob está num estado, ligue `debug`.

## Limitações

- O fundo é fixo: mudanças de iluminação ou objetos que passam a fazer parte do cenário depois do
  trecho usado (uma mala deixada antes do fim do trecho, por exemplo) aparecem como blobs ou entram no
  fundo.
- Câmera fixa é obrigatória. O fundo também precisa vir do mesmo vídeo (mesma resolução e cenário).
- A distância entre bagagem e pessoa é em pixels da imagem, sem corrigir a perspectiva.
