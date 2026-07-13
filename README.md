# detector-movimento

Script simples de deteccao de movimento usando a webcam. Usa background subtraction (MOG2) do OpenCV pra achar o que mudou de um frame pro outro, desenha uma caixa em volta e, se quiser, ja salva o clipe em video e uma foto do momento.

Fiz isso pra brincar com visao computacional e ter algo tipo uma cameraminha de seguranca caseira, sem depender de app de terceiro.

## como funciona

1. le a webcam frame a frame
2. converte pra cinza, borra um pouco pra reduzir ruido
3. joga no subtrator de fundo (MOG2), que aprende como e a cena "parada"
4. o que sobra na mascara e o que mudou -> se a area for grande o suficiente, considera movimento
5. quando detecta, comeca a gravar um `.avi` e salva uma foto `.jpg` na pasta de saida
6. se ficar um tempo sem movimento (cooldown), fecha a gravacao

Fica um log em `gravacoes/eventos.log` com hora de cada evento.

## rodando

```
pip install -r requirements.txt
python detector.py
```

Aperta `q` na janela do video pra sair.

### opcoes

```
python detector.py --camera 0 --min-area 900 --sensibilidade 16 --cooldown 3 --saida gravacoes
```

- `--camera` indice da webcam (se tiver mais de uma, testa 0, 1, 2...)
- `--min-area` area minima do contorno pra contar como movimento real (sobe esse valor se estiver detectando coisa demais, tipo sombra de folha balancando)
- `--sensibilidade` varThreshold do MOG2 - abaixa pra ficar mais sensivel, sobe pra ficar mais tolerante
- `--cooldown` segundos sem movimento ate parar de gravar
- `--sem-janela` roda sem abrir preview (pra deixar rodando em background)
- `--sem-gravar` so mostra as caixas na tela, nao salva nada

## coisas que reparei testando

- os primeiros ~30 frames o MOG2 ainda ta aprendendo o fundo, entao ignoro deteccao nesse intervalo pra nao gerar um monte de evento falso logo que abre
- mudanca de luz (nuvem passando, sol pela janela) as vezes conta como movimento. ajustar `--min-area` pra cima ajuda
- gravacoes ficam em `.avi` com codec XVID, da pra converter pra mp4 depois com ffmpeg se precisar

## possiveis proximos passos

- mandar notificacao (telegram/email) quando detectar
- suportar RTSP pra usar com camera IP em vez de webcam usb
- opcao de gravar so a regiao com movimento, nao o frame inteiro
