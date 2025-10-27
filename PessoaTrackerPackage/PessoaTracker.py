#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np
from ament_index_python.packages import get_package_share_directory
import os

# FIX: Força uso do backend X11 em vez de Wayland
os.environ['QT_QPA_PLATFORM'] = 'xcb'

def comparar_ssim(rosto1, rosto2, threshold=0.5):
    """
    Compara rostos usando SSIM (Structural Similarity Index).
    Mede similaridade estrutural entre imagens.
    
    Retorna: (são_iguais, similaridade)
    """
    if rosto1 is None or rosto2 is None:
        return False, 0.0
    
    try:
        # Converte para escala de cinza
        gray1 = cv2.cvtColor(rosto1['imagem'], cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(rosto2['imagem'], cv2.COLOR_BGR2GRAY)
        
        # Redimensiona para o mesmo tamanho
        size = (100, 100)
        gray1 = cv2.resize(gray1, size)
        gray2 = cv2.resize(gray2, size)
        
        # Calcula médias
        mean1 = np.mean(gray1)
        mean2 = np.mean(gray2)
        
        # Calcula variâncias
        var1 = np.var(gray1)
        var2 = np.var(gray2)
        
        # Calcula covariância
        cov = np.mean((gray1 - mean1) * (gray2 - mean2))
        
        # Constantes para estabilidade
        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2
        
        # Calcula SSIM
        ssim = ((2 * mean1 * mean2 + c1) * (2 * cov + c2)) / \
               ((mean1**2 + mean2**2 + c1) * (var1 + var2 + c2))
        
        return ssim >= threshold, float(ssim)
    except Exception as e:
        print(f"Erro na comparação: {e}")
        return False, 0.0

class PessoaTracker(Node):
    def __init__(self):
        super().__init__('pessoa_tracker')

        # QoS para reliable transport
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Subscribers para a D435
        self.color_sub = self.create_subscription(
            Image,
            '/robot1/D435_1/color/image_raw',  # Atualizado para D435
            self.color_callback,
            qos_profile
        )

        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            '/robot1/D435_1/color/camera_info',  # Atualizado para D435
            self.camera_info_callback,
            qos_profile
        )

        # Publisher para comandos de velocidade
        self.cmd_vel_pub = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        # Bridge para conversão de mensagens ROS para OpenCV
        self.bridge = CvBridge()

        # Variáveis de estado
        self.frame = None
        self.camera_matrix = None
        self.distortion_coeffs = None
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.image_width = None
        self.image_height = None

        # Variáveis do tracker
        self.rosto = None
        self.ultimoRosto = None
        self.pessoa_alvo_detectada = False
        self.similaridade = 0.0

        # Parâmetros de controle (ajustados para D435)
        self.declare_parameter('kp_linear', 0.3)  # Ganho proporcional linear
        self.declare_parameter('kp_angular', 1.0)  # Ganho proporcional angular (aumentado devido ao FOV da D435)
        self.declare_parameter('max_linear_speed', 0.5)  # Velocidade linear máxima (m/s)
        self.declare_parameter('max_angular_speed', 1.2)  # Velocidade angular máxima (rad/s)
        self.declare_parameter('search_angular_speed', 0.6)  # Velocidade de busca (rad/s)
        self.declare_parameter('target_area', 8000)  # Área desejada do bounding box (ajustada para D435)

        self.kp_linear = self.get_parameter('kp_linear').value
        self.kp_angular = self.get_parameter('kp_angular').value
        self.max_linear_speed = self.get_parameter('max_linear_speed').value
        self.max_angular_speed = self.get_parameter('max_angular_speed').value
        self.search_angular_speed = self.get_parameter('search_angular_speed').value
        self.target_area = self.get_parameter('target_area').value

        # Timer para processamento (30 FPS)
        self.timer = self.create_timer(1.0 / 30.0, self.timer_callback)

        # Carrega o classificador Haar Cascade para detecção de rostos
        cascade_path = os.path.join(get_package_share_directory('your_package_name'), 'data', 'haarcascade_frontalface_default.xml')
        if not os.path.exists(cascade_path):
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        self.get_logger().info('PessoaTracker inicializado para D435. Aguardando imagens...')

    def camera_info_callback(self, msg):
        self.camera_matrix = np.array(msg.k).reshape(3, 3)
        self.distortion_coeffs = np.array(msg.d)
        self.fx = self.camera_matrix[0, 0]
        self.fy = self.camera_matrix[1, 1]
        self.cx = self.camera_matrix[0, 2]
        self.cy = self.camera_matrix[1, 2]
        self.image_width = msg.width
        self.image_height = msg.height
        self.get_logger().info(f'Informações da câmera D435 carregadas: {self.image_width}x{self.image_height}')

    def color_callback(self, msg):
        try:
            self.frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Erro ao converter imagem: {e}')

    def timer_callback(self):
        if self.frame is None or self.face_cascade is None:
            return

        # Converte para escala de cinza
        gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)

        # Detecta rostos no frame (ajustado para D435)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=6,  # Aumentado para reduzir falsos positivos devido ao ruído da D435
            minSize=(30, 30)
        )

        # Processa rosto atual
        self.rosto = None
        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            rosto_roi = self.frame[y:y+h, x:x+w]
            self.rosto = {
                'posicao': (x, y),
                'dimensoes': (w, h),
                'coordenadas': (x, y, w, h),
                'imagem': rosto_roi.copy(),
                'frame_completo': self.frame.copy(),
                'area': w * h,
                'centro': (x + w//2, y + h//2)
            }

        # Verifica se é a pessoa alvo
        self.pessoa_alvo_detectada = False
        self.similaridade = 0.0
        if self.rosto is not None and self.ultimoRosto is not None:
            self.pessoa_alvo_detectada, self.similaridade = comparar_ssim(self.rosto, self.ultimoRosto, threshold=0.5)

        # Publica comandos de velocidade
        self.publish_velocity()

        # Desenha retângulos e informações no frame (para debug/visualização)
        self.draw_debug_info(faces)

    def draw_debug_info(self, faces):
        frame_display = self.frame.copy()
        for i, (x, y, w, h) in enumerate(faces):
            if self.pessoa_alvo_detectada and i == 0:
                cor = (0, 255, 0)  # Verde - é o alvo!
                texto = 'ALVO DETECTADO!'
            else:
                cor = (255, 255, 0)  # Ciano - pessoa desconhecida
                texto = 'Pessoa detectada'

            cv2.rectangle(frame_display, (x, y), (x+w, y+h), cor, 3)
            cv2.putText(frame_display, texto, (x, y-10), 
                        cv2.FONT_HERSHEY_TRIPLEX, 0.6, cor, 2)

            if self.pessoa_alvo_detectada and i == 0:
                cv2.putText(frame_display, f'Similaridade: {self.similaridade:.2%}', (x, y+h+20),
                           cv2.FONT_HERSHEY_TRIPLEX, 0.5, cor, 2)

        cv2.putText(frame_display, f'Pessoas detectadas: {len(faces)}', (10, 30),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.7, (255, 255, 255), 2)

        if self.ultimoRosto is not None:
            status = "ALVO SALVO - Rastreando..."
            cor_status = (0, 255, 0)
        else:
            status = "SEM ALVO - Pressione 's' para salvar"
            cor_status = (0, 165, 255)

        cv2.putText(frame_display, status, (10, 60),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.6, cor_status, 2)

        if self.pessoa_alvo_detectada:
            cv2.putText(frame_display, ">>> SEGUIR PESSOA <<<", (10, 90),
                       cv2.FONT_HERSHEY_TRIPLEX, 0.8, (0, 255, 0), 2)
        else:
            if self.ultimoRosto is not None:
                cv2.putText(frame_display, "ALVO PERDIDO - Procurando...", (10, 90),
                           cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow('Deteccao de Pessoa', frame_display)
        cv2.waitKey(1)

    def publish_velocity(self):
        twist = Twist()
        if self.pessoa_alvo_detectada and self.rosto is not None:
            centro_x, centro_y = self.rosto['centro']
            area = self.rosto['area']

            # Erro angular (proporcional ao offset horizontal)
            error_angular = (centro_x - self.cx) / self.image_width  # Normalizado [-1, 1]

            # Erro linear (baseado na área - tamanho indica distância)
            error_linear = (self.target_area - area) / self.target_area

            # Velocidades
            twist.angular.z = np.clip(self.kp_angular * error_angular, -self.max_angular_speed, self.max_angular_speed)
            twist.linear.x = np.clip(self.kp_linear * error_linear, -self.max_linear_speed / 2, self.max_linear_speed)

            self.get_logger().info(f'Alvo detectado - Linear: {twist.linear.x:.2f}, Angular: {twist.angular.z:.2f}')
        else:
            if self.ultimoRosto is not None:
                twist.angular.z = self.search_angular_speed
                twist.linear.x = 0.0
                self.get_logger().info('Alvo perdido - Procurando...')
            else:
                twist.linear.x = 0.0
                twist.angular.z = 0.0

        self.cmd_vel_pub.publish(twist)

    def save_target(self):
        if self.rosto is not None:
            self.ultimoRosto = self.rosto.copy()
            self.get_logger().info('✓ ALVO SALVO!')
            cv2.imwrite('alvo_salvo.jpg', self.rosto['imagem'])
            self.get_logger().info("Imagem salva como 'alvo_salvo.jpg'")

    def reset_target(self):
        self.ultimoRosto = None
        self.get_logger().info('✓ Alvo resetado!')

def main(args=None):
    rclpy.init(args=args)
    tracker = PessoaTracker()

    try:
        rclpy.spin(tracker)
    except KeyboardInterrupt:
        pass
    finally:
        tracker.cmd_vel_pub.publish(Twist())  # Para o robô
        tracker.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()