import cv2
import numpy as np
import argparse
import os
import threading
import time
from datetime import datetime

try:
    import winsound
    TEM_SOM = True
except ImportError:
    TEM_SOM = False

PASTA_BASE = os.path.dirname(os.path.abspath(__file__))
MODELO_ROSTO = os.path.join(PASTA_BASE, "modelos", "face_detection_yunet.onnx")


def parse_args():
    p = argparse.ArgumentParser(description="Detecta movimento pela webcam, tenta reconhecer o que se mexeu e grava clipes automaticamente")
    p.add_argument("--camera", type=int, default=0, help="indice da webcam (padrao 0)")
    p.add_argument("--min-area", type=int, default=180, help="area minima (em pixels, na escala de processamento) pra considerar que e movimento - baixo o suficiente pra pegar ate dedo (padrao 180)")
    p.add_argument("--sensibilidade", type=int, default=9, help="varThreshold do MOG2 - quanto menor, mais sensivel a movimento pequeno (padrao 9)")
    p.add_argument("--largura-processo", type=int, default=640, help="largura usada pra detectar movimento - mais alto pega detalhe menor mas custa mais fps (padrao 640, nunca passa da resolucao real da camera)")
    p.add_argument("--saida", default="gravacoes", help="pasta onde salvar os clipes e capturas")
    p.add_argument("--cooldown", type=float, default=3.0, help="segundos sem movimento ate parar de gravar")
    p.add_argument("--intervalo-reconhecimento", type=int, default=5, help="roda o reconhecimento facial 1 a cada N frames (padrao 5). subir o numero da mais fps")
    p.add_argument("--sem-reconhecimento", action="store_true", help="desliga o reconhecimento de rosto/pessoa, fica so no contorno generico")
    p.add_argument("--sem-som", action="store_true", help="desliga o beep quando detecta movimento")
    p.add_argument("--sem-janela", action="store_true", help="roda sem abrir janela de preview (util em servidor/headless)")
    p.add_argument("--sem-gravar", action="store_true", help="so mostra o feed com as caixas, nao salva nada em disco")
    return p.parse_args()


def apita(rotulo):
    if not TEM_SOM:
        return
    freq = {"rosto": 1900, "alvo": 1300, "movimento": 950, "pequeno": 700}.get(rotulo, 950)
    threading.Thread(target=winsound.Beep, args=(freq, 130), daemon=True).start()


def timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def log_evento(caminho_log, texto):
    linha = f"{datetime.now().isoformat(timespec='seconds')} - {texto}\n"
    with open(caminho_log, "a", encoding="utf-8") as f:
        f.write(linha)


class LeitorCamera:
    """le a webcam numa thread separada, assim o loop principal nao fica preso no cap.read()
    enquanto processa o frame anterior. o 'ler' so devolve quando tem frame NOVO (por id),
    senao a gente acaba reprocessando/regravando o mesmo frame varias vezes e o video sai
    em camera lenta."""

    def __init__(self, indice):
        self.cap = cv2.VideoCapture(indice)
        self.ok = self.cap.isOpened()
        self.frame = None
        self.frame_id = 0
        if self.ok:
            self.ok, self.frame = self.cap.read()
            self.frame_id = 1
        self.rodando = self.ok
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        if self.ok:
            self.thread.start()

    def _loop(self):
        while self.rodando:
            ok, frame = self.cap.read()
            with self.cond:
                self.ok = ok
                if ok:
                    self.frame = frame
                    self.frame_id += 1
                else:
                    self.rodando = False
                self.cond.notify_all()

    def ler(self, ultimo_id=None, timeout=1.0):
        with self.cond:
            if ultimo_id is not None and self.rodando:
                self.cond.wait_for(lambda: self.frame_id != ultimo_id or not self.rodando, timeout=timeout)
            if self.frame is None:
                return False, None, self.frame_id
            return self.ok, self.frame.copy(), self.frame_id

    def propriedades(self):
        largura = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        altura = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1:
            fps = 20.0
        return largura, altura, fps

    def parar(self):
        self.rodando = False
        self.thread.join(timeout=1)
        self.cap.release()


# reconhecimento so roda dentro da area onde ja tem movimento (ROI bem menor que o frame
# inteiro) e so 1 a cada N frames - rede neural nao e de graca, sem esse gate o fps despenca.
# rosto usa a YuNet (rede de verdade, onnx, ~230kb, vem do proprio opencv zoo). pra corpo
# inteiro sem rosto visivel (de costas, longe, etc) uso uma heuristica de silhueta -
# proporcao altura/largura tipica de gente em pe. e heuristica mesmo, nao e magica, por
# isso o rotulo fica marcado como estimativa.
CORES_ROTULO = {
    "pequeno": (0, 220, 220),
    "movimento": (60, 220, 60),
    "alvo": (0, 200, 255),
    "rosto": (0, 90, 255),
}
LIMIAR_PEQUENO = 4500  # area (w*h, na resolucao real) abaixo disso conta como movimento fino - dedo, mao de longe, etc
PRIORIDADE_ROTULO = {"pequeno": 0, "movimento": 1, "alvo": 2, "rosto": 3}


def cria_detector_rosto():
    if not os.path.isfile(MODELO_ROSTO):
        return None
    return cv2.FaceDetectorYN_create(MODELO_ROSTO, "", (320, 320), score_threshold=0.75)


def parece_pessoa_em_pe(w, h):
    if h == 0:
        return False
    proporcao = h / w
    return 1.3 <= proporcao <= 4.0 and h >= 60


def classifica_regiao(frame, detector_rosto, caixa, largura, altura):
    x, y, w, h = caixa
    pad = int(0.3 * max(w, h))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(largura, x + w + pad), min(altura, y + h + pad)
    roi = frame[y0:y1, x0:x1]

    if roi.shape[0] >= 40 and roi.shape[1] >= 40 and detector_rosto is not None:
        detector_rosto.setInputSize((roi.shape[1], roi.shape[0]))
        _, rostos = detector_rosto.detect(roi)
        if rostos is not None and len(rostos) > 0:
            return "rosto"

    if parece_pessoa_em_pe(w, h):
        return "alvo"

    return "pequeno" if (w * h) < LIMIAR_PEQUENO else "movimento"


def desenha_mira(frame, x, y, w, h, cor, rotulo=None, tam=16, esp=2):
    """caixa estilo mira/reticulo tatico em vez de retangulo cheio"""
    for px, py, dx, dy in [(x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
        cv2.line(frame, (px, py), (px + tam * dx, py), cor, esp)
        cv2.line(frame, (px, py), (px, py + tam * dy), cor, esp)

    cx, cy = x + w // 2, y + h // 2
    if rotulo in ("rosto", "alvo"):
        cv2.drawMarker(frame, (cx, cy), cor, cv2.MARKER_CROSS, markerSize=10, thickness=1)

    if rotulo and rotulo != "movimento":
        textos = {"rosto": "ROSTO", "alvo": "ALVO (estimado)", "pequeno": "mov. fino"}
        texto = textos.get(rotulo, rotulo)
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_PLAIN, 1.1, 1)
        cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y - 4), (0, 0, 0), -1)
        cv2.putText(frame, texto, (x + 3, y - 8), cv2.FONT_HERSHEY_PLAIN, 1.1, cor, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{cx},{cy}", (x, y + h + 16), cv2.FONT_HERSHEY_PLAIN, 0.9, cor, 1, cv2.LINE_AA)


def desenha_moldura_tatica(frame, largura, altura, tam=22, cor=(0, 160, 60)):
    """cantos tipo visor de camera militar/FLIR, so pra dar identidade visual ao app"""
    esp = 2
    for px, py, dx, dy in [(4, 4, 1, 1), (largura - 4, 4, -1, 1), (4, altura - 4, 1, -1), (largura - 4, altura - 4, -1, -1)]:
        cv2.line(frame, (px, py), (px + tam * dx, py), cor, esp)
        cv2.line(frame, (px, py), (px, py + tam * dy), cor, esp)


def desenha_varredura(frame, largura, altura, contador_frames, cor=(0, 120, 40)):
    """linha de scan subindo e descendo, ativa quando ta so monitorando (visual tipo radar)"""
    periodo = altura * 2
    pos = contador_frames % periodo
    y = pos if pos < altura else periodo - pos
    faixa = frame[max(0, y - 1):y + 1, :]
    if faixa.size:
        cv2.line(frame, (0, y), (largura, y), cor, 1, cv2.LINE_AA)


def desenha_hud(frame, largura, altura, gravando, fps_real, eventos, contador_frames, rotulo_atual):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (largura, 34), (12, 12, 12), -1)
    cv2.rectangle(overlay, (0, altura - 26), (largura, altura), (12, 12, 12), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    piscando = (contador_frames // 12) % 2 == 0
    if gravando and piscando:
        cv2.circle(frame, (18, 17), 6, (0, 0, 255), -1)
    elif gravando:
        cv2.circle(frame, (18, 17), 6, (50, 50, 50), -1)
    else:
        cv2.circle(frame, (18, 17), 5, (0, 200, 0), -1)

    if gravando and rotulo_atual != "movimento":
        status = f"GRAVANDO // {rotulo_atual.upper()}"
    elif gravando:
        status = "GRAVANDO"
    else:
        status = "MONITORANDO"
    cv2.putText(frame, status, (32, 23), cv2.FONT_HERSHEY_PLAIN, 1.2, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(frame, datetime.now().strftime("%H:%M:%S"), (largura - 80, 23), cv2.FONT_HERSHEY_PLAIN, 1.1, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.putText(frame, f"{fps_real:4.0f} FPS", (10, altura - 9), cv2.FONT_HERSHEY_PLAIN, 1.0, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(frame, f"EVENTOS: {eventos:03d}", (largura - 140, altura - 9), cv2.FONT_HERSHEY_PLAIN, 1.0, (170, 170, 170), 1, cv2.LINE_AA)

    cor_borda = (0, 0, 255) if gravando else (0, 120, 40)
    cv2.rectangle(frame, (0, 0), (largura - 1, altura - 1), cor_borda, 2 if gravando else 1)
    desenha_moldura_tatica(frame, largura, altura, cor=cor_borda)


def main():
    args = parse_args()
    cv2.setUseOptimized(True)

    if not args.sem_gravar:
        os.makedirs(args.saida, exist_ok=True)
    log_path = os.path.join(args.saida, "eventos.log")

    camera = LeitorCamera(args.camera)
    if not camera.ok:
        print(f"nao consegui abrir a camera {args.camera}")
        return

    largura, altura, fps_camera = camera.propriedades()
    largura_proc = min(args.largura_processo, largura)
    escala = largura_proc / largura
    altura_proc = int(altura * escala)

    bg_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=args.sensibilidade, detectShadows=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    detector_rosto = None
    if not args.sem_reconhecimento:
        detector_rosto = cria_detector_rosto()
        if detector_rosto is None:
            print("aviso: modelo de reconhecimento facial nao encontrado em modelos/, seguindo so com deteccao de movimento")

    gravando = False
    writer = None
    ultimo_movimento = 0
    eventos_contados = 0
    frames_pra_estabilizar = 30  # deixa o MOG2 aprender o fundo antes de considerar movimento
    contador_frames = 0
    prev_time = time.time()
    ultimo_id = None
    rotulo_atual = "movimento"
    ultimo_rotulo_grande = "movimento"

    if not args.sem_janela:
        cv2.namedWindow("detector de movimento", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("detector de movimento", largura, altura)

    print(f"iniciado (processando a {largura_proc}x{altura_proc}, exibindo a {largura}x{altura}). 'q' pra sair.")

    while True:
        ok, frame, ultimo_id = camera.ler(ultimo_id)
        if not ok or frame is None:
            print("perdi o sinal da camera")
            break

        contador_frames += 1

        frame_proc = cv2.resize(frame, (largura_proc, altura_proc), interpolation=cv2.INTER_AREA)
        cinza = cv2.cvtColor(frame_proc, cv2.COLOR_BGR2GRAY)
        cinza = cv2.GaussianBlur(cinza, (5, 5), 0)

        mascara = bg_sub.apply(cinza)
        mascara[mascara == 127] = 0  # sombra, nao conta como movimento
        mascara = cv2.erode(mascara, kernel, iterations=1)
        mascara = cv2.dilate(mascara, kernel, iterations=2)

        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        caixas = []
        if contador_frames > frames_pra_estabilizar:
            for c in contornos:
                if cv2.contourArea(c) < args.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                caixas.append((int(x / escala), int(y / escala), int(w / escala), int(h / escala)))

        movimento_no_frame = len(caixas) > 0

        # cada caixa recebe seu proprio rotulo - dedo/coisa pequena e barato (so tamanho),
        # ja rosto/pessoa passa pelo classificador, entao so roda no maior alvo grande do
        # frame e so a cada N frames, senao o fps desce rapido
        caixa_grande = None
        rotulos_caixas = {}
        for caixa in caixas:
            _, _, w, h = caixa
            if (w * h) < LIMIAR_PEQUENO:
                rotulos_caixas[caixa] = "pequeno"
            else:
                rotulos_caixas[caixa] = None
                if caixa_grande is None or (w * h) > (caixa_grande[2] * caixa_grande[3]):
                    caixa_grande = caixa

        if caixa_grande is not None and not args.sem_reconhecimento and contador_frames % args.intervalo_reconhecimento == 0:
            ultimo_rotulo_grande = classifica_regiao(frame, detector_rosto, caixa_grande, largura, altura)

        for caixa, rotulo in rotulos_caixas.items():
            if rotulo is None:
                rotulo = ultimo_rotulo_grande
            desenha_mira(frame, *caixa, CORES_ROTULO.get(rotulo, (60, 220, 60)), rotulo)

        if movimento_no_frame:
            rotulos_presentes = [r if r is not None else ultimo_rotulo_grande for r in rotulos_caixas.values()]
            rotulo_atual = max(rotulos_presentes, key=lambda r: PRIORIDADE_ROTULO.get(r, 0))
        else:
            rotulo_atual = "movimento"

        agora = time.time()

        if movimento_no_frame:
            ultimo_movimento = agora
            if not gravando and not args.sem_gravar:
                nome_base = timestamp()
                caminho_video = os.path.join(args.saida, f"clip_{nome_base}.avi")
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                writer = cv2.VideoWriter(caminho_video, fourcc, fps_camera, (largura, altura))
                cv2.imwrite(os.path.join(args.saida, f"foto_{nome_base}.jpg"), frame)
                log_evento(log_path, f"movimento iniciado ({rotulo_atual}) -> {caminho_video}")
                gravando = True
                eventos_contados += 1
                if not args.sem_som:
                    apita(rotulo_atual)
                print(f"[+] {rotulo_atual} detectado, gravando em {caminho_video}")

        if gravando and (agora - ultimo_movimento) > args.cooldown:
            gravando = False
            if writer is not None:
                writer.release()
                writer = None
            log_evento(log_path, "movimento parou, gravacao encerrada")
            print("[-] parou o movimento, fechei a gravacao")

        if gravando and writer is not None:
            writer.write(frame)

        fps_real = 1 / (agora - prev_time) if agora != prev_time else 0
        prev_time = agora

        if not args.sem_janela:
            if not gravando:
                desenha_varredura(frame, largura, altura, contador_frames)
            desenha_hud(frame, largura, altura, gravando, fps_real, eventos_contados, contador_frames, rotulo_atual)
            cv2.imshow("detector de movimento", frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break

    if writer is not None:
        writer.release()
    camera.parar()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
