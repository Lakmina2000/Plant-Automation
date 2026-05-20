import sys
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, 
                            QStackedWidget, QGridLayout, QHBoxLayout, QFrame, QSizePolicy)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QFont, QIcon, QColor, QPalette
from ZScoreCleaningWindow import ZScoreCleaningPage
from IQRCleaningWindow import IQRCleaningPage
from ModelCleaningWindow import ModelBasedCleaningPage
from FinalDatasetCleaningWindow import FinalDatasetPage
from CustomModelTrainingWindow import ModelTrainingPage
from PredictionWindow import PredictionPage
from PLCConnectionsWindow import PLCConnectionsPage
from ModelPLCWindow import ModelPLCPage

#VACCUM LEVEL,OUTLET AIR TEMPERATURE,LIQUOR LINE 2 TEMPERATURE,LIQUOR LINE PRESSURE 02,LIQUOR LINE 01 TEMPERATURE,LIQUOR LINE PRESSURE 01,LIQUOR FLOW RATE,INLET AIR TEMPERATURE,COOLING CHUTE SPEED,CO2_PRESSURE,AIR FLOW RATE#3.84, 3.730000019, 4.22, 3.7599999980000,3.8699998860000 

# 257.342 

class StepButton(QPushButton):
    """Custom styled button for process steps"""
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setMinimumHeight(50)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet("""
            QPushButton {
                background-color: #0078D7;
                color: white;
                border-radius: 4px;
                font-size: 13px;
                font-weight: bold;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #1684D9;
            }
            QPushButton:pressed {
                background-color: #005A9E;
            }
        """)


class StepFrame(QFrame):
    """Frame for each process step"""
    def __init__(self, step_number, step_title, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet("""
            QFrame {
                background-color: #F7F7F7;
                border-radius: 8px;
                border: 1px solid #E0E0E0;
            }
        """)
        
        layout = QVBoxLayout(self)
        
        # Step header
        header = QLabel(f"Step {step_number}: {step_title}")
        header.setStyleSheet("font-size: 14px; font-weight: bold; color: #333333; padding: 5px;")
        
        layout.addWidget(header)
        layout.setContentsMargins(15, 15, 15, 15)


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.PAGE_INDEX = {
            "main": 0,
            "z_score": 1,
            "iqr": 2,
            "model": 3,
            "final_dataset": 4,
            "model_train": 5,
            "prediction": 6,
            "PLC_connections": 7,
            "model_PLC": 8
        }

        self.setWindowTitle("AI Process Controller")
        self.setGeometry(100, 100, 1000, 700)
        self.setup_ui()
        
    def setup_ui(self):
        # Apply global stylesheet
        self.setStyleSheet("""
            QWidget {
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QLabel {
                color: #333333;
            }
        """)
        
        # Create main page widget with grid layout for better organization
        main_page = QWidget()
        main_layout = QVBoxLayout(main_page)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(30, 30, 30, 30)
        
        # Header section
        header_frame = QFrame()
        header_frame.setStyleSheet("""
            QFrame {
                background-color: #1565C0;
                border-radius: 8px;
            }
        """)
        
        header_layout = QHBoxLayout(header_frame)
        
        # Logo/Icon placeholder
        logo_label = QLabel("L")
        logo_label.setStyleSheet("""
            background-color: white;
            color: #1565C0;
            font-size: 24px;
            font-weight: bold;
            border-radius: 20px;
            min-width: 40px;
            max-width: 40px;
            min-height: 40px;
            max-height: 40px;
            qproperty-alignment: AlignCenter;
        """)
        
        # Title
        title_label = QLabel("AI Process Controller")
        title_label.setStyleSheet("""
            font-size: 24px;
            font-weight: bold;
            color: white;
        """)
        
        subtitle_label = QLabel("Data Pipeline for Process Optimization")
        subtitle_label.setStyleSheet("""
            font-size: 14px;
            color: rgba(255, 255, 255, 0.8);
        """)
        
        title_container = QVBoxLayout()
        title_container.addWidget(title_label)
        title_container.addWidget(subtitle_label)
        
        header_layout.addWidget(logo_label)
        header_layout.addLayout(title_container)
        header_layout.addStretch()
        
        main_layout.addWidget(header_frame)
        
        # Create grid for step frames
        steps_grid = QGridLayout()
        steps_grid.setSpacing(15)
        
        # Step 1: Data Cleaning Methods (horizontal arrangement)
        step1_frame = StepFrame("01", "Choose a data cleaning method")
        step1_layout = QHBoxLayout()  # Changed to horizontal layout
        
        z_score_btn = StepButton("Z-Score Cleaning")
        z_score_btn.clicked.connect(lambda: self.switch_page(self.PAGE_INDEX["z_score"]))
        
        iqr_btn = StepButton("IQR Cleaning")
        iqr_btn.clicked.connect(lambda: self.switch_page(self.PAGE_INDEX["iqr"]))
        
        model_btn = StepButton("Model-Based Cleaning")
        model_btn.clicked.connect(lambda: self.switch_page(self.PAGE_INDEX["model"]))
        
        step1_layout.addWidget(z_score_btn)
        step1_layout.addWidget(iqr_btn)
        step1_layout.addWidget(model_btn)
        step1_layout.setContentsMargins(0, 10, 0, 0)
        step1_frame.layout().addLayout(step1_layout)
        
        # Step 2: Final Dataset
        step2_frame = StepFrame("02", "Create your Final Dataset")
        step2_layout = QVBoxLayout()
        
        final_dataset_btn = StepButton("Create Final Dataset")
        final_dataset_btn.clicked.connect(lambda: self.switch_page(self.PAGE_INDEX["final_dataset"]))
        
        step2_layout.addWidget(final_dataset_btn)
        step2_layout.setContentsMargins(0, 10, 0, 0)
        step2_frame.layout().addLayout(step2_layout)
        
        # Step 3: Model Training
        step3_frame = StepFrame("03", "Train your Model")
        step3_layout = QVBoxLayout()
        
        model_train_btn = StepButton("Model Training")
        model_train_btn.clicked.connect(lambda: self.switch_page(self.PAGE_INDEX["model_train"]))
        
        step3_layout.addWidget(model_train_btn)
        step3_layout.setContentsMargins(0, 10, 0, 0)
        step3_frame.layout().addLayout(step3_layout)
        
        # Step 4: Test Model
        step4_frame = StepFrame("04", "Test your Model")
        step4_layout = QVBoxLayout()
        
        prediction_btn = StepButton("Make Predictions")
        prediction_btn.clicked.connect(lambda: self.switch_page(self.PAGE_INDEX["prediction"]))
        
        step4_layout.addWidget(prediction_btn)
        step4_layout.setContentsMargins(0, 10, 0, 0)
        step4_frame.layout().addLayout(step4_layout)
        
        # Step 5: PLC Connections
        step5_frame = StepFrame("05", "Create the PLC connections File")
        step5_layout = QVBoxLayout()
        
        PLC_connections_btn = StepButton("Create PLC Connections")
        PLC_connections_btn.clicked.connect(lambda: self.switch_page(self.PAGE_INDEX["PLC_connections"]))
        
        step5_layout.addWidget(PLC_connections_btn)
        step5_layout.setContentsMargins(0, 10, 0, 0)
        step5_frame.layout().addLayout(step5_layout)
        
        # Step 6: Connect Model with PLC
        step6_frame = StepFrame("06", "Connect the Model with the PLC")
        step6_layout = QVBoxLayout()
        
        Model_PLC_btn = StepButton("Connect Model with PLC")
        Model_PLC_btn.clicked.connect(lambda: self.switch_page(self.PAGE_INDEX["model_PLC"]))
        
        step6_layout.addWidget(Model_PLC_btn)
        step6_layout.setContentsMargins(0, 10, 0, 0)
        step6_frame.layout().addLayout(step6_layout)
        
        # Modified layout - Step 1 and 2 span full width, others in 2-column layout
        steps_grid.addWidget(step1_frame, 0, 0, 1, 2)  # Span 2 columns
        steps_grid.addWidget(step2_frame, 1, 0, 1, 2)  # Span 2 columns
        steps_grid.addWidget(step3_frame, 2, 0)        # Column 1
        steps_grid.addWidget(step4_frame, 2, 1)        # Column 2
        steps_grid.addWidget(step5_frame, 3, 0)        # Column 1
        steps_grid.addWidget(step6_frame, 3, 1)        # Column 2
        
        main_layout.addLayout(steps_grid)
        
        # Footer with version info and author
        footer_layout = QHBoxLayout()
        
        powered_by_label = QLabel("Powered by Lakmina Chandrajith")
        powered_by_label.setStyleSheet("color: #555555; font-size: 11px;")
        
        version_label = QLabel("v1.1.0")
        version_label.setStyleSheet("color: #888888; font-size: 11px;")
        version_label.setAlignment(Qt.AlignRight)
        
        footer_layout.addWidget(powered_by_label)
        footer_layout.addStretch()
        footer_layout.addWidget(version_label)
        
        main_layout.addLayout(footer_layout)
        
        # Stack Widget
        self.stacked_widget = QStackedWidget()
        self.stacked_widget.addWidget(main_page)  # Main Page (index 0)
        self.stacked_widget.addWidget(ZScoreCleaningPage(self))
        self.stacked_widget.addWidget(IQRCleaningPage(self))
        self.stacked_widget.addWidget(ModelBasedCleaningPage(self))
        self.stacked_widget.addWidget(FinalDatasetPage(self))
        self.stacked_widget.addWidget(ModelTrainingPage(self))
        self.stacked_widget.addWidget(PredictionPage(self))
        self.stacked_widget.addWidget(PLCConnectionsPage(self))
        self.stacked_widget.addWidget(ModelPLCPage(self))
        
        # Set the stacked widget as the only widget in the main layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stacked_widget)
        
        self.stacked_widget.setCurrentIndex(0)  # Show main page first

    def switch_page(self, index):
        self.stacked_widget.setCurrentIndex(index)


if __name__ == "__main__":
    app = QApplication([])
    
    # Set application style for a modern look
    app.setStyle('Fusion')
    
    # Apply dark palette to application
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(240, 240, 240))
    palette.setColor(QPalette.WindowText, QColor(51, 51, 51))
    app.setPalette(palette)
    
    # Create and show the main window
    window = MainWindow()
    window.show()
    
    # Start the event loop
    sys.exit(app.exec_())