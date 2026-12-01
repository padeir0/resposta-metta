# Resposta ao desafio de processamento de imagens

[Link do desafio](https://github.com/Metta-Innovations/processo-seletivo-2026/)

## Estrutura

```
common.py              código compartilhado: configuração, IoU, cronômetro de abandono, trilhas, vídeo, relatório
requirements.txt       dependências
input/                 vídeos de entrada
abordagem-1/           YOLO no quadro inteiro + ByteTrack nas pessoas (abordagem-1.py, .json, readme.md)
abordagem-2/           subtração de fundo + YOLO nas blobs (abordagem-2.py, .json, readme.md)
abordagem-N/output/    vídeos processados (ver "Vídeos de saída")
abordagem-N/relatorio.txt   logs das execuções (fps, execuções do YOLO, alertas)
tests/                 testes unitários da lógica compartilhada
```

## Instalação

Testado com Python 3.13 e ultralytics 8.4.222 (ver `requirements.txt`). A partir da raiz do repositório:

```
pip install -r requirements.txt
```

Os JSONs usam modelos exportados para OpenVINO, que não ficam no repositório (`.gitignore`).
Para usar os modelos OpenVINO, gere-os com os comandos:

```
cd abordagem-1 && python setup-openvino.py && cd ..   # yolo26s_openvino_model/ (imgsz 1024)
cd abordagem-2 && python setup-openvino.py && cd ..   # yolo26n_openvino_model/ (imgsz 192)
```

Para usar outro modelo ou aceleração em GPU, use a flag
`--set model=X` (onde `X` pode ser `yolo26s.pt`, por exemplo).
As abordagens usam o `imgsz` do JSON. Se for necessário mudar,
altere o JSON ou use `--set imgsz=Y` (onde `Y` pode ser `192`, `640`, `1024`, etc).
Com os modelos OpenVINO, o `imgsz` precisa ser o mesmo da exportação.

## Como executar

Execute de dentro da pasta de cada abordagem (os caminhos do JSON são relativos a ela). O único argumento
obrigatório é o vídeo; o resto está no JSON ao lado do script e pode ser sobrescrito com
`--set chave=valor`. A pasta de saída (`output/`) é criada se não existir.

```
cd abordagem-1 && python abordagem-1.py ../input/sample.mp4     # vídeo em abordagem-1/output/output.mp4
cd abordagem-2 && python abordagem-2.py ../input/sample.mp4     # vídeo em abordagem-2/output/output.mp4
```

O vídeo do desafio é o `sample.mp4` completo (100,7 s; está no repositório do desafio).
Os outros vídeos que usei saíram do dataset AVSS 2007, disponível para [download aqui](http://www-vpu.eps.uam.es/publications/AODsurvey/).

O OpenCV grava o vídeo de saída em MPEG-4 (`mp4v`), que muitos navegadores não tocam. Para
converter para H.264:

```
ffmpeg -i output/output.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart output/output-h264.mp4
```

Testes da lógica compartilhada (`common.py`; não precisam de vídeo nem de modelo), a partir da raiz:

```
python -m unittest discover -s tests
```

## Vídeos de saída

Processados com as configurações entregues nos JSONs. Os vídeos do AVSS 2007 são recortes; os
tempos do recorte estão no nome do arquivo (`1m30-1m50` = de 1:30 a 1:50).

| Vídeo | Abordagem 1 | Abordagem 2 |
|---|---|---|
| `sample.mp4` (desafio), completo | [desafio.mp4](abordagem-1/output/desafio.mp4) | [desafio.mp4](abordagem-2/output/desafio.mp4) |
| AVSS07 EASY, 1:30 a 1:50 | [AVSS07_EASY_1m30-1m50.mp4](abordagem-1/output/AVSS07_EASY_1m30-1m50.mp4) | [AVSS07_EASY_1m30-1m50.mp4](abordagem-2/output/AVSS07_EASY_1m30-1m50.mp4) |
| AVSS07 EASY, 2:35 a 2:45 | [AVSS07_EASY_2m35-2m45.mp4](abordagem-1/output/AVSS07_EASY_2m35-2m45.mp4) | [AVSS07_EASY_2m35-2m45.mp4](abordagem-2/output/AVSS07_EASY_2m35-2m45.mp4) |
| AVSS07 MEDIUM, 1:20 a 1:55 | [AVSS07_MEDIUM_1m20-1m55.mp4](abordagem-1/output/AVSS07_MEDIUM_1m20-1m55.mp4) | [AVSS07_MEDIUM_1m20-1m55.mp4](abordagem-2/output/AVSS07_MEDIUM_1m20-1m55.mp4) |
| AVSS07 MEDIUM (corte) | — | [AVSS07_MEDIUM-CUT.mp4](abordagem-2/output/AVSS07_MEDIUM-CUT.mp4) |
| AVSS07 HARD, 1:30 a 1:50 | [AVSS07_HARD_1m30-1m50.mp4](abordagem-1/output/AVSS07_HARD_1m30-1m50.mp4) | [AVSS07_HARD_1m30-1m50.mp4](abordagem-2/output/AVSS07_HARD_1m30-1m50.mp4) |
| AVSS07 HARD, 2:30 a 2:55 | [AVSS07_HARD_2m30-2m55.mp4](abordagem-1/output/AVSS07_HARD_2m30-2m55.mp4) | [AVSS07_HARD_2m30-2m55.mp4](abordagem-2/output/AVSS07_HARD_2m30-2m55.mp4) |

## Introdução

Como o objetivo é criar um protótipo que serve como parte de um sistema de segurança,
dei valor para conseguir uma solução que rodasse em tempo real.
Além disso, inicialmente, a única máquina de desenvolvimento que tinha disponível era
um Celeron N4020. O OpenVINO não consegue compilar o modelo pra
placa integrada por causa de um bug em aberto, tive que rodar tudo na CPU,
então precisei ser criativo (e paciente) com o uso de recursos. Com isso,
eu acabei focando mais na abordagem 2, que era a que eu conseguia rodar,
até que consegui ir na faculdade para usar o Ryzen do laboratório de matemática.

Uma abordagem com performance melhor também cria mais oportunidades para vender
essa solução como produto: o Celeron que testei é um pouco mais lento que um
Raspberry Pi 5, por exemplo, e, se a solução rodar em um SBC parecido,
o produto pode ser acoplado junto com a câmera em uma solução de hardware único,
com notificações transmitidas por rede cabeada ou wireless a uma central de monitoramento.

## Descrição das abordagens

A abordagem 2 usa background subtraction para separar as áreas de interesse
antes de aplicar YOLO. Achei que background subtraction era um ótimo candidato para
atender o produto final já que as câmeras de segurança geralmente possuem fundo estático,
que nem disponibilizado no vídeo. Na solução, só usei o fundo vazio disponível nos primeiros
segundos do vídeo, mas, num produto final, por diversos motivos, entendo que é necessário
criar um fundo adaptativo (pode ocorrer mudança de iluminação,
reorganização dos objetos estáticos, pinturas, acúmulo de sujeira nas superfícies,
reflexos, etc).

Na abordagem 2, o YOLO serve apenas como rotulador, o tracking é feito
através de IoU nas blobs. O motivo inicial era reduzir a área onde se aplica
o YOLO para melhorar a performance. Desse jeito, conseguimos passar
seções do vídeo (que eu chamei de blobs) para o YOLO em resolução total.
Isso melhora a performance do algoritmo de detecção, processando em tempo real
(mesmo no Celeron) e sucedendo em detectar a bagagem abandonada.

Aplico a abordagem 2 em outros vídeos, providos do dataset AVSS 2007.
Esses vídeos deixam evidente as limitações do algoritmo:
 - A profundidade das cenas prejudica muito o algoritmo que define as blobs,
já que duas blobs distantes parecem mais perto quando analisamos os
pixels da imagem. Uma solução pra isso é usar uma análise de distâncias que
leva em conta a perspectiva (cabe testar: estimativa de profundidade,
inverse perspective mapping, etc). Como a câmera é estática, faz sentido
usar uma técnica com pré-processamento.
 - A geometria das blobs não é levada em conta e prejudica a definição das
blobs. Ao invés de usar quadrados, pode-se experimentar o uso de polígonos.
Se o uso de polígonos deixar o código muito lento, pode-se tentar
calcular o "centro de massa" de cada blob e usar isso pra medir distâncias.
Uma outra possibilidade é estimar o ponto de contato de um objeto com o chão e
usar a distância real estimada (usa a perspectiva do chão)
entre esses pontos de contato.
 - Reflexos prejudicam muito o background subtraction. Acredito que seja
possível melhorar isso mexendo nos parâmetros de configuração (limiar do Y,
tamanho mínimo das blobs, regra de agrupamento, blur, scale, etc).
 - O metrô preenche o quadro e gasta muito processamento à toa.
Pode-se explorar uma ideia de "áreas de desinteresse", rotulada ou manualmente
ou por meio do YOLO, quando ele passa muito tempo sem identificar alguma coisa
naquela região.

Minha abordagem inicial (abordagem 1), além de ser lenta,
não sucedia em alertar sobre a bagagem abandonada por não levar em conta o
comportamento do YOLO de falhar aleatoriamente em detectar os objetos.
Quem corrigiu minha primeira abordagem foi o Claude Sonnet 5.5,
com uma solução parecida (mas não igual) à da abordagem 2, usando memória para lembrar
a localização de malas previamente detectadas. Em um dos vídeos do dataset
AVSS 2007 (MEDIUM), essa solução gerou dois alertas duplicados para a mesma bagagem, já que
as caixas de alerta se sobrepõem. Depois das medições, adicionei a deduplicação: quando uma
bagagem vira alerta, as outras caixas lembradas que se sobrepõem a ela são descartadas, e
uma detecção sobre uma bagagem já abandonada não gera bagagem nova. Refeito depois disso, o
`AVSS07_MEDIUM` gerou um único alerta (ver Resultados).

A abordagem 1 também compartilha de algumas limitações vistas na abordagem 2,
principalmente já que a perspectiva da cena não é levada em conta no cálculo
de distância dos objetos.

## Desenvolvimento do projeto

Contexto: Eu não tinha experiência com o uso de YOLO ou processamento
de vídeos previamente, apenas com processamento de imagens estáticas,
mas muito pouco. Sabia que não teria tempo de abrir um livro de processamento
de imagens, estudar e entregar os desafios a tempo, então dependi do uso de IA
para pesquisar e entender o funcionamento das ferramentas.

Dividi o tempo hábil que tinha da seguinte forma: 
 - Visão geral (1° dia): Procurei artigos pra ver se alguém já tinha resolvido
 algum problema parecido (e achei [esse aqui](https://www.mdpi.com/1424-8220/25/9/2872)).
 Explorei como usar o YOLO e o que ele conseguiria reconhecer, explorei questões de performance
 e alguns modelos refinados, disponibilizados por artigos.
 A ideia de usar background subtraction pra selecionar áreas de interesse
 surgiu aqui, enquanto lia um artigo e via meu Celeron torrar com o YOLO.
 - Prototipagem (2° dia): Desenvolvi o programa passo a passo com o uso
 do Claude Sonnet 5.5 (free). Primeiro o programa pra gerar o background,
 depois o algoritmo de background subtraction, tracking e rotulação. No total
 foram 12 programas até chegar no protótipo final que conseguia reconhecer
 com sucesso a bagagem abandonada.
 - Refatoração e documentação (3° dia): Descrevi o processo de desenvolvimento,
 a arquitetura da solução final, as considerações, etc. Usei o Claude Sonnet 5.5
 para modularizar o código, refatorar o processamento de argumentos no uso de um
 arquivo `.json` para configuração e fazer code-review. Também procurei novos datasets
 para validar melhor as abordagens.
 - Desenvolvimento da Abordagem 1 (4° dia): Finalmente com acesso a um processador
 mais potente, eu consegui desenvolver a abordagem 1 e processar novos datasets.
 Também escrevi esse documento
 (só usei a IA pra gerar as tabelas e a documentação de instalação, que depois eu editei).

## Resultados

Rótulo das tabelas:
 - A1 = YOLO no quadro inteiro + ByteTrack nas pessoas (`yolo26s`, imgsz 1024).
 - A2 = subtração de fundo + YOLO nos recortes (`yolo26n`, imgsz 192). Tempos em segundos do vídeo.

### Alertas por vídeo (Ryzen 5 5600GT)

| Vídeo | Duração | Abordagem 1 | Abordagem 2 |
|---|---|---|---|
| `sample.mp4` | 100,7 s | 1 alerta: sozinha desde 69,0 → alerta em 79,0 | 1 alerta: 70,8 → 80,8 |
| `AVSS07_EASY` | 182,5 s | 1 alerta: 96,0 → 106,0 | 0 alertas |
| `AVSS07_MEDIUM` | 161,1 s | 1 alerta: 92,4 → 102,5 | 1 alerta: 94,0 → 104,0 |
| `AVSS07_HARD` | 212,4 s (25 fps) | 1 alerta: 161,2 → 171,2 | 0 alertas |

O `AVSS07_MEDIUM` da abordagem 1 foi refeito depois da deduplicação (no Celeron N4020, com
`yolo26s`). Antes dela eram 3 alertas para a mesma mala (92,4 → 102,5; 92,5 → 102,8; 92,6 → 103,8).
Os outros vídeos da abordagem 1 não foram refeitos: tinham um único alerta, e a deduplicação só
atua depois que um alerta existe, então o resultado deles não muda.

Cada vídeo possui um único momento em que uma bagagem é abandonada (4 eventos). A abordagem 1
alertou nos 4, sem alertas extras. A abordagem 2 deixou de alertar em 2 deles (falsos negativos).
Alertas extras para o mesmo evento contariam como falsos positivos: foi o caso da abordagem 1 no
MEDIUM antes da deduplicação (6 alertas no total, precisão 0,67 e recall 1,00).

| | Alertas | Verdadeiros positivos | Falsos positivos | Falsos negativos | Precisão | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Abordagem 1 | 4 | 4 | 0 | 0 | 1,00 | 1,00 |
| Abordagem 2 | 2 | 2 | 0 | 2 | 1,00 | 0,50 |

Não há anotação do instante exato do abandono em cada vídeo, então o tempo de detecção
não foi medido, só o fato de ter havido ou não o alerta.

### Velocidade

| Máquina | Vídeo | A1 fps (× tempo real) | A2 fps (× tempo real) | A2 / A1 | YOLO por frame (A1) | YOLO por frame (A2) |
|---|---|---|---|---|---|---|
| Ryzen 5 5600GT | `sample.mp4` | 15,1 (0,50x) | 127,0 (4,23x) | 8,4x | 0,33 | 0,22 |
| Ryzen 5 5600GT | EASY | 16,2 (0,54x) | 91,5 (3,05x) | 5,6x | 0,33 | 0,29 |
| Ryzen 5 5600GT | MEDIUM | 15,8 (0,53x) | 95,6 (3,19x) | 6,1x | 0,33 | 0,39 |
| Ryzen 5 5600GT | HARD | 15,8 (0,63x) | 85,9 (3,44x) | 5,4x | 0,33 | 0,52 |
| Celeron N4020 | `sample.mp4` | 5,1 (0,17x) com `yolo26n`/640; 2,8 (0,09x) com `yolo26n`/1024 | 32,0 (1,07x) | 6,3x / 11,4x | 0,33 | 0,22 |
| Celeron N4020 | EASY | — | 27,6 (0,92x) | — | — | 0,29 |
| Celeron N4020 | MEDIUM | 0,9 (0,03x) com `yolo26s` | 24,2 (0,81x) | 27x | 0,33 | 0,39 |
| Celeron N4020 | HARD | — | 21,3 (0,85x) | — | — | 0,52 |

Na linha do `sample.mp4` do Celeron, a razão A2/A1 é calculada contra a A1 a 640 e a 1024, nessa ordem.
As duas A1 do `sample.mp4` no Celeron usam `yolo26n` e deram 0 alertas, então não são comparáveis com as A1 do Ryzen (`yolo26s`).
A A1 do MEDIUM no Celeron usa `yolo26s`, como no Ryzen, e gerou o mesmo alerta (bagagem #126, 92,4 → 102,5), mas a 0,03x o tempo real.
No Ryzen, usando `yolo26s`, também não foi possível gerar alerta com `imgsz` menor que `1024`.

### Observações

- Os modelos e o `imgsz` diferem entre as abordagens, então a razão A2/A1 mistura a estratégia com o tamanho do modelo.
- Nos AVSS a A2 usa o fundo dos primeiros 0,5 s (`fundo_inicio = 0.0`), todos têm cena vazia no começo.

## Conclusão

Dentre as duas abordagens, minha preferida é a segunda por apresentar melhor performance e oportunidades de melhoria,
mesmo que, nos vídeos testados, a primeira tenha sido melhor na detecção: alertou nos 4 eventos
sem alertas extras (precisão e recall 1,00), contra 2 dos 4 da segunda (recall 0,50).
Escolho a segunda abordagem porque ela serve como um bom protótipo para desenvolver um produto final
capaz de relatar abandonos de bagagens em tempo real,
desde que suas limitações sejam corrigidas e levadas em conta no momento de instalação.

