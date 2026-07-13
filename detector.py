import cv2
import numpy as np
import argparse
import os
import time
from datetime import datetime


def parse_args():
    p = argparse.ArgumentParser(description="Detecta movimento pela webcam e grava clipes automaticamente")
    p.add_argument("--camera", type=int, default=0, help="indice da webcam (padrao 0)")
    p.add_argument("--min-area", type=int, default=900, help="area minima (em pixels) pra considerar que e movimento de verdade")
    p.add_argument("--sensibilidade", type=int, default=16, help="varThreshold do MOG2 - quanto menor, mais sensivel (padrao 16)")
    p.add_argument("--saida", default="gravacoes", help="pasta onde salvar os clipes e capturas")
    p.add_argument("--cooldown", type=float, default=3.0, help="segundos sem movimento ate parar de gravar")
    p.add_argument("--sem-janela", action="store_true", help="roda sem abrir janela de preview (util em servidor/headless)")
    p.add_argument("--sem-gravar", action="store_true", help="so mostra o feed com as caixas, nao salva nada em disco")
    return p.parse_args()


def timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def log_evento(caminho_log, texto):
    linha = f"{datetime.now().isoformat(timespec='seconds')} - {texto}\n"
    with open(caminho_log, "a", encoding="utf-8") as f:
        f.write(linha)


def main():
    args = parse_args()

    if not args.sem_gravar:
        os.makedirs(args.saida, exist_ok=True)
    log_path = os.path.join(args.saida, "eventos.log")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"nao consegui abrir a camera {args.camera}")
        return

    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps_camera = cap.get(cv2.CAP_PROP_FPS)
    if not fps_camera or fps_camera <= 1:
        fps_camera = 20.0

    bg_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=args.sensibilidade, detectShadows=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    gravando = False
    writer = None
    ultimo_movimento = 0
    frames_pra_estabilizar = 30  # deixa o MOG2 aprender o fundo antes de considerar movimento
    contador_frames = 0
    prev_time = time.time()

    print("iniciado. 'q' pra sair.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("perdi o sinal da camera")
            break

        contador_frames += 1
        cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cinza = cv2.GaussianBlur(cinza, (21, 21), 0)

        mascara = bg_sub.apply(cinza)
        mascara[mascara == 127] = 0  # sombra, nao conta como movimento
        mascara = cv2.erode(mascara, kernel, iterations=1)
        mascara = cv2.dilate(mascara, kernel, iterations=2)

        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        movimento_no_frame = False
        if contador_frames > frames_pra_estabilizar:
            for c in contornos:
                if cv2.contourArea(c) < args.min_area:
                    continue
                movimento_no_frame = True
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        agora = time.time()

        if movimento_no_frame:
            ultimo_movimento = agora
            if not gravando and not args.sem_gravar:
                nome_base = timestamp()
                caminho_video = os.path.join(args.saida, f"clip_{nome_base}.avi")
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                writer = cv2.VideoWriter(caminho_video, fourcc, fps_camera, (largura, altura))
                cv2.imwrite(os.path.join(args.saida, f"foto_{nome_base}.jpg"), frame)
                log_evento(log_path, f"movimento iniciado -> {caminho_video}")
                gravando = True
                print(f"[+] movimento detectado, gravando em {caminho_video}")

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
            status = "GRAVANDO" if gravando else "monitorando"
            cor_status = (0, 0, 255) if gravando else (200, 200, 200)
            cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor_status, 2)
            cv2.putText(frame, f"{fps_real:.0f} fps", (largura - 90, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow("detector de movimento", frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break

    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
