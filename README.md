# detector-movimento

Deteccao de movimento em tempo real usando a webcam. Usa background subtraction (MOG2) do OpenCV pra achar o que mudou de um frame pro outro, tenta reconhecer se o que se mexeu e um rosto ou uma pessoa inteira, desenha um HUD tatico em cima do video e, se quiser, ja grava o clipe e uma foto do momento.

Fiz isso pra brincar com visao computacional e ter algo tipo uma camera de seguranca caseira, sem depender de app de terceiro nem mandar video pra nuvem de ninguem.

## como funciona

1. a webcam e lida numa thread separada (`LeitorCamera`), assim o loop principal nunca fica travado esperando frame novo enquanto processa o anterior
2. cada frame passa por um resize pra uma resolucao de trabalho, cinza, blur leve e vai pro subtrator de fundo (MOG2), que aprende como e a cena "parada"
3. o que sobra na mascara vira contorno -> cada contorno grande o suficiente e uma caixa de movimento
4. caixa pequena (tipo dedo, mao de longe) e classificada direto por tamanho como "movimento fino". caixa grande passa por um detector de rosto de verdade (rede neural YuNet, onnx, roda local, sem internet) - achou rosto, marca ROSTO; nao achou mas o formato e de gente em pe, marca ALVO (estimado, e heuristica de proporcao altura/largura, nao e magica)
5. quando tem movimento, comeca a gravar um `.avi`, salva uma foto `.jpg` e da um beep (frequencia diferente pra cada tipo de deteccao)
6. se ficar um tempo sem movimento (cooldown), fecha a gravacao

Fica um log em `gravacoes/eventos.log` com hora e tipo de cada evento.

## rodando

```
pip install -r requirements.txt
python detector.py
```

Aperta `q` na janela do video pra sair. A janela e redimensionavel, arrasta a borda que o conteudo acompanha.

### opcoes

```
python detector.py --camera 0 --min-area 180 --sensibilidade 9 --cooldown 3 --saida gravacoes
```

- `--camera` indice da webcam (se tiver mais de uma, testa 0, 1, 2...)
- `--min-area` area minima do contorno pra contar como movimento (padrao ja bem baixo, pra pegar ate dedo)
- `--sensibilidade` varThreshold do MOG2 - abaixa pra ficar mais sensivel, sobe pra ficar mais tolerante
- `--largura-processo` resolucao usada pra detectar movimento (padrao 640, nunca passa da resolucao real da camera). mais alto pega detalhe menor, custa mais fps
- `--intervalo-reconhecimento` de quantos em quantos frames roda o classificador de rosto/pessoa
- `--sem-reconhecimento` desliga a classificacao, fica so no contorno generico
- `--sem-som` desliga o beep
- `--cooldown` segundos sem movimento ate parar de gravar
- `--sem-janela` roda sem abrir preview (pra deixar rodando em background)
- `--sem-gravar` so mostra as caixas na tela, nao salva nada

## coisas que reparei testando

- os primeiros ~30 frames o MOG2 ainda ta aprendendo o fundo, entao ignoro deteccao nesse intervalo pra nao gerar um monte de evento falso logo que abre
- com a sensibilidade la em baixo (padrao atual), em ambiente com pouca luz o ruido do sensor da camera as vezes conta como "movimento fino" tambem - se ficar detectando parede parada, sobe `--sensibilidade` e/ou `--min-area`
- o classificador de "ALVO" (pessoa inteira sem rosto visivel) e so uma heuristica de proporcao da caixa, nao e rede neural - erra fácil se a pessoa tiver agachada ou de lado
- gravacoes ficam em `.avi` com codec XVID, da pra converter pra mp4 depois com ffmpeg se precisar
- o modelo de reconhecimento facial (`modelos/face_detection_yunet.onnx`, ~230kb) e o YuNet oficial do repositorio [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo), roda 100% local via `cv2.dnn`

## possiveis proximos passos

- mandar notificacao (telegram/email) quando detectar
- suportar RTSP pra usar com camera IP em vez de webcam usb
- opcao de gravar so a regiao com movimento, nao o frame inteiro
- trocar a heuristica do "ALVO" por um detector de corpo inteiro de verdade
