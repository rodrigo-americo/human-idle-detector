import cv2
from detector.pose_detector import PoseDetector
from detector.movimento_v3 import MovimentoV3
from detector.timer import TimerParado
import time 

pd = PoseDetector()
mov = MovimentoV3(export_csv=True, csv_path="events.csv")  # exporta eventos
timer = TimerParado()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 30)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    kp = pd.detectar(frame)  # retorna np.array (N,3) ou None

    if kp is not None:
        esta_parado, nivel = mov.esta_parado(kp)
        tempo = timer.atualizar(esta_parado)

        if not mov.calibrated:
            texto = f"CALIBRANDO... mov={nivel:.5f}"
            cor = (0,255,255)
        else:
            texto = f"{'PARADO' if esta_parado else 'MOVIMENTO'} | mov={nivel:.5f} | t={tempo:.1f}s"
            cor = (0,255,0) if esta_parado else (0,0,255)

        cv2.putText(frame, texto, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor, 2)

    cv2.imshow("Detecção - v3.0 (leve IA)", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
