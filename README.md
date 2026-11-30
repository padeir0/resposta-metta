# Resposta ao desafio de processamento de imagens

[Link do desafio](https://github.com/Metta-Innovations/processo-seletivo-2026/)

> **Nota de revisão.** O texto a partir de "Contexto importante" é o relato original do trabalho e
> descreve o estado anterior. Desde então a abordagem 1 foi corrigida (a identidade da bagagem passou a
> ser a posição dela, e não o ID do ByteTrack: ver [abordagem-1/readme.md](abordagem-1/readme.md)), então
> a frase "não consegue resolver o desafio" vale só para a versão anterior. O código que as duas
> abordagens compartilham foi movido para [common.py](common.py).

## Estrutura

```
common.py              código compartilhado: configuração, IoU, cronômetro de abandono, trilhas, vídeo, relatório
requirements.txt       dependências
input/                 vídeos de entrada
abordagem-1/           YOLO no quadro inteiro + ByteTrack nas pessoas (abordagem-1.py, .json, readme.md)
abordagem-2/           subtração de fundo + YOLO nas blobs (abordagem-2.py, .json, readme.md)
```

## Instalação

Python 3.8 ou mais novo. A partir da raiz do repositório:

```
pip install -r requirements.txt
```

Os JSONs usam modelos exportados para OpenVINO, que não ficam no repositório (`.gitignore`). Gere-os uma vez:

```
cd abordagem-1 && python setup-openvino.py && cd ..   # yolo26s_openvino_model/ (imgsz 1024)
cd abordagem-2 && python setup-openvino.py && cd ..   # yolo26n_openvino_model/ (imgsz 192)
```

Sem OpenVINO, use os pesos `.pt` (baixados pelo `ultralytics` na primeira execução), por exemplo
`--set model=yolo26s.pt`; o `imgsz` é o do JSON.

## Como executar

Execute de dentro da pasta de cada abordagem (os caminhos do JSON são relativos a ela). O único argumento
obrigatório é o vídeo; o resto está no JSON ao lado do script e pode ser sobrescrito com
`--set chave=valor`. A pasta de saída (`output/`) é criada se não existir.

```
cd abordagem-1 && python abordagem-1.py ../input/sample.mp4     # vídeo em abordagem-1/output/yolo.mp4
cd abordagem-2 && python abordagem-2.py ../input/sample.mp4     # vídeo em abordagem-2/output/blobs.mp4
```

O vídeo do desafio é o `sample.mp4` completo (100,7 s; está no repositório do desafio). O
`input/sample-cutted.mp4` é só o trecho de 42,9 s a 72,7 s: o dono da mochila se afasta por volta de 69 s
e o vídeo acaba 3,7 s depois, menos que os 10 s de `time_to_abandon`, então nenhuma das duas abordagens
consegue emitir alerta nele.

O vídeo de saída mostra, para cada pessoa ou blob, a caixa, o ID (`#12`) e a trajetória dos últimos 3 s
(`mostrar_id`, `trilha_segundos`); na bagagem, o estado (`acompanhada`, `sozinha`, `estacionaria`
com o cronômetro `sozinha X/10 s`, e `abandonada` em vermelho).

Contexto importante: a única maquina de desenvolvimento que tenho é um
Celeron N4020 e o OpenVINO não consegue compilar o modelo pra
placa integrada por causa de um bug em aberto, tive que rodar tudo na CPU,
então precisei ser criativo (e paciente) com o uso de recursos.

A abordagem 1 usa YOLO no quadro inteiro do vídeo e o tracker embutido ByteTrack para detectar as pessoas
e as bagagens antes de aplicar o critério de bagagem abandonada. Infelizmente
não consegue resolver o desafio: a bagagem para de ser detectada assim que uma
pessoa deixa de estar perto dela. Além disso, no meu glorioso Celeron,
essa abordagem não chega a tempo real, mesmo aumentando
o stride. O processamento é de 3 a 5 vezes mais lento que o tempo real,
processando a 7~10fps, comparado aos 30fps do vídeo original.

A abordagem 2 usa background subtraction para separar as áreas de interesse
antes de aplicar YOLO. O YOLO serve apenas como rotulador, o tracking é feito
através de IoU nas blobs. O motivo inicial era reduzir a área onde se aplica
o YOLO para melhorar a performance. Desse jeito, conseguimos passar
seções do vídeo (que eu chamei de blobs) para o YOLO em resolução total.
Isso melhora a performance do algoritmo de detecção, processando 1.4x
mais rápido (>40fps) que o tempo real no video do desafio e
sucedendo em detectar a bagagem abandonada.

Aplico a abordagem 2 em outros vídeos, providos do dataset AVSS2007.
Esses vídeos deixam evidente as limitações do algoritmo:
 - A profundidade das cenas prejudica muito o algoritmo que define as blobs,
já que duas blobs distantes parecem mais perto quando analisamos os
pixels da imagem. Uma solução pra isso é usar uma análise de distâncias que
leva em conta a perspectiva (cabe testar: estimativa de profundidade,
inverse perspective mapping, etc). Como a câmera é estática, faz sentido
usar uma técnica com preprocessamento.
 - A geometria das blobs não é levada em conta e prejudica a definição das
blobs. Ao invés de usar quadrados, pode-se experimentar o uso de poligonos.
Se o uso de poligonos deixar o código muito lento, pode-se tentar
calcular o "centro de massa" de cada blob e usar isso pra medir distâncias.
 - Reflexos prejudicam muito o background subtraction. Acredito que seja
possível melhorar isso mexendo nos parametros de configuração (limiar do Y,
tamanho minimo das blobs, regra de agrupamento, blur, scale, etc).
 - O metrô preenche o quadro e gasta muito processamento atoa.
Pode-se explorar uma idéia de "áreas de desinteresse", rotulada ou manualmente
ou por meio do YOLO, quando ele passa muito tempo sem identificar alguma coisa
naquela região.

## Desenvolvimento do projeto

Contexto: Eu não tinha experiência com o uso de YOLO ou processamento
de vídeos previamente, apenas com processamento de imagens estáticas,
mas muito pouco.

Dividi o tempo hábil que tinha em 3 etapas: 
 - Visão geral (1° dia): Procurei artigos pra ver se alguém já tinha resolvido
 algum problema parecido (e achei alguns). Explorei como usar o YOLO e
 o que ele conseguiria reconhecer, explorei questões de performance
 e modelos alguns modelos refinados, disponibilizados por artigos.
 A idéia de usar background subtraction pra selecionar áreas de interesse
 surgiu aqui, enquanto lia um artigo e via meu Celeron torrar com o YOLO.
 - Prototipagem (2° dia): Desenvolvi o programa passo a passo com o uso
 do Claude Sonnet 5.5 (free). Primeiro o programa pra gerar o background,
 depois o algoritmo de background subtraction, tracking e rotulação. No total
 foram 12 programas até chegar no protótipo final que conseguia reconhecer
 com sucesso a bagagem abandonada.
 - Refatoração e documentação (2° e 3° dia): Descrevi (estou descrevendo)
 o processo de desenvolvimento, a arquitetura da solução final, as considerações,
 etc.
