import snap7
import struct
from snap7.type import Areas
import time
import pickle
import os
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, 
                            QPushButton, QFileDialog, QTextEdit, QMessageBox, 
                            QScrollArea, QFrame, QGridLayout, QSpinBox)
from PyQt5.QtCore import Qt

class PLCConnectionsPage(QWidget):
    def __init__(self, parent):
        super().__init__()
        # Initialize layout and parent reference
        self.PAGE_INDEX = {
            "main": 0,
            "z_score": 1,
            "iqr": 2,
            "model": 3,
            "final_dataset": 4,
            "model_train": 5,
            "plc_connections": 6
        }
        
        # Create a client instance
        self.plc = snap7.client.Client()

        # PLC Connection Settings
        self.PLC_IP = "192.168.0.1"  # Replace with your PLC IP
        self.RACK = 0  # Usually 0 for ET200SP
        self.SLOT = 1  # Usually 1 for ET200SP

        # Analog Input & Output Addresses
        self.AI_ADDRESS = 68  # AI Input Address
        self.AQ_ADDRESS = 64  # AQ Output Address
        
        self.parent = parent  # Store parent reference
        self.main_layout = QVBoxLayout()
        
        # Title Label for the PLC Connections page
        self.label = QLabel("PLC Connections")
        self.label.setStyleSheet("font-size: 14px; font-weight: bold;")
        self.main_layout.addWidget(self.label)
        
        # Add file input field to load existing configuration
        self.load_layout = QHBoxLayout()
        self.load_label = QLabel("Load existing configuration:")
        self.load_path = QLineEdit()
        self.load_path.setPlaceholderText("C:/path/to/existing/config.pkl")
        self.browse_load_button = QPushButton("Browse")
        self.browse_load_button.clicked.connect(self.browse_load_file)
        self.load_button = QPushButton("Load")
        self.load_button.clicked.connect(self.load_configuration)
        self.load_layout.addWidget(self.load_label)
        self.load_layout.addWidget(self.load_path)
        self.load_layout.addWidget(self.browse_load_button)
        self.load_layout.addWidget(self.load_button)
        self.main_layout.addLayout(self.load_layout)
        
        # Create a scroll area for the main content
        self.main_scroll_area = QScrollArea()
        self.main_scroll_area.setWidgetResizable(True)
        self.main_scroll_content = QWidget()
        self.main_scroll_layout = QVBoxLayout(self.main_scroll_content)
        
        # Input fields for number of connections
        self.analog_inputs_layout = QHBoxLayout()
        self.analog_inputs_label = QLabel("Number of Analog Input Only Connections:")
        self.analog_inputs_count = QSpinBox()
        self.analog_inputs_count.setMinimum(0)
        self.analog_inputs_count.setMaximum(50)
        self.analog_inputs_layout.addWidget(self.analog_inputs_label)
        self.analog_inputs_layout.addWidget(self.analog_inputs_count)
        self.main_scroll_layout.addLayout(self.analog_inputs_layout)
        
        self.analog_layout = QHBoxLayout()
        self.analog_label = QLabel("Number of Analog Bidirectional Connections:")
        self.analog_count = QSpinBox()
        self.analog_count.setMinimum(0)
        self.analog_count.setMaximum(50)
        self.analog_layout.addWidget(self.analog_label)
        self.analog_layout.addWidget(self.analog_count)
        self.main_scroll_layout.addLayout(self.analog_layout)
        
        self.digital_inputs_layout = QHBoxLayout()
        self.digital_inputs_label = QLabel("Number of Digital Input Only Connections:")
        self.digital_inputs_count = QSpinBox()
        self.digital_inputs_count.setMinimum(0)
        self.digital_inputs_count.setMaximum(50)
        self.digital_inputs_layout.addWidget(self.digital_inputs_label)
        self.digital_inputs_layout.addWidget(self.digital_inputs_count)
        self.main_scroll_layout.addLayout(self.digital_inputs_layout)
        
        self.digital_layout = QHBoxLayout()
        self.digital_label = QLabel("Number of Digital Bidirectional Connections:")
        self.digital_count = QSpinBox()
        self.digital_count.setMinimum(0)
        self.digital_count.setMaximum(50)
        self.digital_layout.addWidget(self.digital_label)
        self.digital_layout.addWidget(self.digital_count)
        self.main_scroll_layout.addLayout(self.digital_layout)
        
        # Output location
        self.output_layout = QHBoxLayout()
        self.output_label = QLabel("Save configuration to:")
        self.output_path = QLineEdit()
        self.output_path.setPlaceholderText("C:/path/to/save/config.pkl")
        self.browse_output_button = QPushButton("Browse")
        self.browse_output_button.clicked.connect(self.browse_output_location)
        self.output_layout.addWidget(self.output_label)
        self.output_layout.addWidget(self.output_path)
        self.output_layout.addWidget(self.browse_output_button)
        self.main_scroll_layout.addLayout(self.output_layout)
        
        # Submit button
        self.submit_button = QPushButton("Submit")
        self.submit_button.clicked.connect(self.create_connection_fields)
        self.main_scroll_layout.addWidget(self.submit_button)
        
        # Container for dynamically created fields (will be filled after submit)
        self.fields_container = QWidget()
        self.fields_layout = QVBoxLayout(self.fields_container)
        
        # Create scroll area for the connection fields
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(self.fields_container)
        self.scroll_area.setVisible(False)  # Initially hidden
        self.scroll_area.setMinimumHeight(350)
        self.main_scroll_layout.addWidget(self.scroll_area)
        
        # Process Button
        self.process_button = QPushButton("Process PLC Connections")
        self.process_button.setStyleSheet("background-color: green; color: white;")
        self.process_button.clicked.connect(self.process_connections)
        self.process_button.setVisible(False)  # Initially hidden
        self.main_scroll_layout.addWidget(self.process_button)
        
        # Back Button
        self.back_button = QPushButton("Go Back")
        self.back_button.clicked.connect(lambda: parent.switch_page(self.PAGE_INDEX["main"]))
        self.main_scroll_layout.addWidget(self.back_button)
        
        # Process Log
        self.log_label = QLabel("Process Log:")
        self.log_label.setStyleSheet("font-size: 10px; font-weight: bold;")
        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setStyleSheet("background-color: black; color: white;")
        self.log_output.setMinimumHeight(350)
        self.main_scroll_layout.addWidget(self.log_label)
        self.main_scroll_layout.addWidget(self.log_output)

        # Complete the main scroll area setup
        self.main_scroll_area.setWidget(self.main_scroll_content)
        self.main_layout.addWidget(self.main_scroll_area)
        
        # Store references to connection input fields
        self.analog_input_only = []
        self.analog_connections = []
        self.digital_input_only = []
        self.digital_connections = []
        
        # Store references to group widgets
        self.analog_input_only_group = None
        self.analog_connections_group = None
        self.digital_input_only_group = None
        self.digital_connections_group = None
        
        # Set the layout for the page
        self.setLayout(self.main_layout)
    
    def browse_load_file(self):
        """Browse for an existing configuration file to load"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Configuration File", "", "Pickle Files (*.pkl)"
        )
        if file_path:
            self.load_path.setText(file_path)
    
    def load_configuration(self):
        """Load an existing configuration file"""
        try:
            load_path = self.load_path.text()
            if not load_path or not os.path.exists(load_path):
                self.log_output.append("Error: Please specify a valid configuration file path.")
                return
                
            with open(load_path, 'rb') as f:
                config_data = pickle.load(f)
                
            if len(config_data) != 4:
                self.log_output.append("Error: Invalid configuration file format.")
                return
                
            # Extract configuration data
            list_analog_input_only = config_data[0]
            list_analog_connections = config_data[1]
            list_digital_input_only = config_data[2]
            list_digital_connections = config_data[3]
            
            # Set count values
            self.analog_inputs_count.setValue(len(list_analog_input_only))
            self.analog_count.setValue(len(list_analog_connections))
            self.digital_inputs_count.setValue(len(list_digital_input_only))
            self.digital_count.setValue(len(list_digital_connections))
            
            # Create fields based on counts
            self.create_connection_fields()
            
            # Populate analog input only fields
            for i, conn_data in enumerate(list_analog_input_only):
                if i < len(self.analog_input_only):
                    conn = self.analog_input_only[i]
                    conn['input_tag'].setText(str(conn_data[0]))
                    conn['input_pin'].setText(str(conn_data[1]))
                    conn['input_max'].setText(str(conn_data[3]))
                    conn['input_min'].setText(str(conn_data[2]))
                    # print(len(conn_data))
                    
                    # Set actual min/max if available
                    if len(conn_data) > 5:
                        conn['input_actual_max'].setText(str(conn_data[5]))
                    if len(conn_data) > 4:
                        conn['input_actual_min'].setText(str(conn_data[4]))
                    
                    # Set memory fields if available
                    if len(conn_data) > 6:
                        conn['input_memory_tag'].setText(str(conn_data[6]))
                    if len(conn_data) > 7:
                        conn['input_memory_address'].setText(str(conn_data[7]))
            
            # Populate analog bidirectional connections
            for i, conn_data in enumerate(list_analog_connections):
                if i < len(self.analog_connections):
                    conn = self.analog_connections[i]
                    # Input section
                    conn['input_tag'].setText(str(conn_data[0]))
                    conn['input_pin'].setText(str(conn_data[1]))
                    conn['input_max'].setText(str(conn_data[3]))
                    conn['input_min'].setText(str(conn_data[2]))
                    
                    # Set actual min/max if available
                    if len(conn_data) > 5:
                        conn['input_actual_max'].setText(str(conn_data[5]))
                    if len(conn_data) > 4:
                        conn['input_actual_min'].setText(str(conn_data[4]))
                    
                    # Output section
                    if len(conn_data) > 6:
                        conn['output_tag'].setText(str(conn_data[6]))
                    if len(conn_data) > 7:
                        conn['output_pin'].setText(str(conn_data[7]))
                    if len(conn_data) > 9:
                        conn['output_max'].setText(str(conn_data[9]))
                    if len(conn_data) > 8:
                        conn['output_min'].setText(str(conn_data[8]))
                    
                    # Set actual output min/max if available
                    if len(conn_data) > 11:
                        conn['output_actual_max'].setText(str(conn_data[11]))
                    if len(conn_data) > 10:
                        conn['output_actual_min'].setText(str(conn_data[10]))
                    
                    # Set offsets if available
                    if len(conn_data) > 12:
                        conn['off_set_input'].setText(str(conn_data[12]))
                    if len(conn_data) > 13:
                        conn['off_set_output'].setText(str(conn_data[13]))
                    
                    # Set memory fields if available
                    if len(conn_data) > 14:
                        conn['input_memory_tag'].setText(str(conn_data[14]))
                    if len(conn_data) > 15:
                        conn['input_memory_address'].setText(str(conn_data[15]))
                    if len(conn_data) > 16:
                        conn['output_memory_tag'].setText(str(conn_data[16]))
                    if len(conn_data) > 17:
                        conn['output_memory_address'].setText(str(conn_data[17]))
            
            # Populate digital input only connections
            for i, conn_data in enumerate(list_digital_input_only):
                if i < len(self.digital_input_only):
                    conn = self.digital_input_only[i]
                    if len(conn_data) > 0:
                        conn['input_tag'].setText(str(conn_data[0]))
                    if len(conn_data) > 1:
                        conn['input_pin'].setText(str(conn_data[1]))
                    
                    # Set memory fields if available
                    if len(conn_data) > 2:
                        conn['input_memory_tag'].setText(str(conn_data[2]))
                    if len(conn_data) > 3:
                        conn['input_memory_address'].setText(str(conn_data[3]))
            
            # Populate digital bidirectional connections
            for i, conn_data in enumerate(list_digital_connections):
                if i < len(self.digital_connections):
                    conn = self.digital_connections[i]
                    if len(conn_data) > 0:
                        conn['input_tag'].setText(str(conn_data[0]))
                    if len(conn_data) > 1:
                        conn['input_pin'].setText(str(conn_data[1]))
                    if len(conn_data) > 2:
                        conn['output_tag'].setText(str(conn_data[2]))
                    if len(conn_data) > 3:
                        conn['output_pin'].setText(str(conn_data[3]))
                    
                    # Set memory fields if available
                    if len(conn_data) > 4:
                        conn['input_memory_tag'].setText(str(conn_data[4]))
                    if len(conn_data) > 5:
                        conn['input_memory_address'].setText(str(conn_data[5]))
                    if len(conn_data) > 6:
                        conn['output_memory_tag'].setText(str(conn_data[6]))
                    if len(conn_data) > 7:
                        conn['output_memory_address'].setText(str(conn_data[7]))
            
            # Set the output path to match the input path by default
            self.output_path.setText(load_path)
            
            self.log_output.append(f"Successfully loaded configuration from {load_path}")
            
        except Exception as e:
            self.log_output.append(f"Error loading configuration: {str(e)}")
    
    def browse_output_location(self):
        """Browse for output file location"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Configuration File", "", "Pickle Files (*.pkl)"
        )
        if file_path:
            # Add .pkl extension if not provided
            if not file_path.endswith('.pkl'):
                file_path += '.pkl'
            self.output_path.setText(file_path)
    
    def create_connection_fields(self):
        # Clear any existing fields
        self.clear_fields()
        
        num_analog_inputs = self.analog_inputs_count.value()
        num_analog = self.analog_count.value()
        num_digital_inputs = self.digital_inputs_count.value()
        num_digital = self.digital_count.value()
        
        if num_analog_inputs == 0 and num_analog == 0 and num_digital_inputs == 0 and num_digital == 0:
            QMessageBox.warning(self, "Warning", "Please enter at least one connection.")
            return
        
        # Create analog input only fields
        if num_analog_inputs > 0 or True:  # Always create the group even if count is 0
            analog_inputs_group = QFrame()
            analog_inputs_group.setFrameShape(QFrame.StyledPanel)
            analog_inputs_group_layout = QVBoxLayout(analog_inputs_group)
            
            analog_inputs_title = QLabel(f"Analog Input Only Connections ({num_analog_inputs})")
            analog_inputs_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            analog_inputs_group_layout.addWidget(analog_inputs_title)
            
            # Create fields for existing analog input connections
            for i in range(num_analog_inputs):
                connection_frame = self.create_analog_input_only_connection(i)
                analog_inputs_group_layout.addWidget(connection_frame)
            
            # Add button to add new analog input only connection
            add_analog_input_button = QPushButton("Add Analog Input Only Connection")
            add_analog_input_button.clicked.connect(self.add_analog_input_only_connection)
            analog_inputs_group_layout.addWidget(add_analog_input_button)
            
            self.fields_layout.addWidget(analog_inputs_group)
            self.analog_input_only_group = analog_inputs_group
        
        # Create analog bidirectional connection fields
        if num_analog > 0 or True:  # Always create the group even if count is 0
            analog_group = QFrame()
            analog_group.setFrameShape(QFrame.StyledPanel)
            analog_group_layout = QVBoxLayout(analog_group)
            
            analog_title = QLabel(f"Analog Bidirectional Connections ({num_analog})")
            analog_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            analog_group_layout.addWidget(analog_title)
            
            # Create fields for existing analog bidirectional connections
            for i in range(num_analog):
                connection_frame = self.create_analog_bidirectional_connection(i)
                analog_group_layout.addWidget(connection_frame)
            
            # Add button to add new analog bidirectional connection
            add_analog_button = QPushButton("Add Analog Bidirectional Connection")
            add_analog_button.clicked.connect(self.add_analog_bidirectional_connection)
            analog_group_layout.addWidget(add_analog_button)
            
            self.fields_layout.addWidget(analog_group)
            self.analog_connections_group = analog_group
        
        # Create digital input only fields
        if num_digital_inputs > 0 or True:  # Always create the group even if count is 0
            digital_inputs_group = QFrame()
            digital_inputs_group.setFrameShape(QFrame.StyledPanel)
            digital_inputs_group_layout = QVBoxLayout(digital_inputs_group)
            
            digital_inputs_title = QLabel(f"Digital Input Only Connections ({num_digital_inputs})")
            digital_inputs_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            digital_inputs_group_layout.addWidget(digital_inputs_title)
            
            # Create fields for existing digital input connections
            for i in range(num_digital_inputs):
                connection_frame = self.create_digital_input_only_connection(i)
                digital_inputs_group_layout.addWidget(connection_frame)
            
            # Add button to add new digital input only connection
            add_digital_input_button = QPushButton("Add Digital Input Only Connection")
            add_digital_input_button.clicked.connect(self.add_digital_input_only_connection)
            digital_inputs_group_layout.addWidget(add_digital_input_button)
            
            self.fields_layout.addWidget(digital_inputs_group)
            self.digital_input_only_group = digital_inputs_group
        
        # Create digital bidirectional connection fields
        if num_digital > 0 or True:  # Always create the group even if count is 0
            digital_group = QFrame()
            digital_group.setFrameShape(QFrame.StyledPanel)
            digital_group_layout = QVBoxLayout(digital_group)
            
            digital_title = QLabel(f"Digital Bidirectional Connections ({num_digital})")
            digital_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            digital_group_layout.addWidget(digital_title)
            
            # Create fields for existing digital bidirectional connections
            for i in range(num_digital):
                connection_frame = self.create_digital_bidirectional_connection(i)
                digital_group_layout.addWidget(connection_frame)
            
            # Add button to add new digital bidirectional connection
            add_digital_button = QPushButton("Add Digital Bidirectional Connection")
            add_digital_button.clicked.connect(self.add_digital_bidirectional_connection)
            digital_group_layout.addWidget(add_digital_button)
            
            self.fields_layout.addWidget(digital_group)
            self.digital_connections_group = digital_group
        
        # Show the scroll area and process button
        self.scroll_area.setVisible(True)
        self.process_button.setVisible(True)
        
        # Log message
        self.log_output.append(f"Created connection fields: {num_analog_inputs} analog input only, {num_analog} analog bidirectional, {num_digital_inputs} digital input only, {num_digital} digital bidirectional.")

    
    def create_analog_bidirectional_connection(self, index):
        """Create an analog bidirectional connection frame with fields"""
        connection_frame = QFrame()
        connection_frame.setFrameShape(QFrame.Box)
        connection_layout = QVBoxLayout(connection_frame)
        
        connection_title = QLabel(f"Bidirectional Connection {index+1}")
        connection_title.setStyleSheet("font-weight: bold;")
        connection_layout.addWidget(connection_title)
        
        # Input section
        input_group = QFrame()
        input_layout = QGridLayout(input_group)
        input_title = QLabel("Input")
        input_title.setStyleSheet("color: blue;")
        input_layout.addWidget(input_title, 0, 0, 1, 4)
        
        # Input fields
        input_layout.addWidget(QLabel("Tag Name:"), 1, 0)
        input_tag = QLineEdit()
        input_tag.setPlaceholderText(f"Analog_In_{index+1}")
        input_layout.addWidget(input_tag, 1, 1)
        
        input_layout.addWidget(QLabel("Pin Number:"), 1, 2)
        input_pin = QLineEdit()
        input_pin.setPlaceholderText("IW64")
        input_layout.addWidget(input_pin, 1, 3)
        
        input_layout.addWidget(QLabel("Min Scale:"), 2, 0)
        input_min = QLineEdit()
        input_min.setPlaceholderText("0.0")
        input_layout.addWidget(input_min, 2, 1)
        
        input_layout.addWidget(QLabel("Max Scale:"), 2, 2)
        input_max = QLineEdit()
        input_max.setPlaceholderText("10.0")
        input_layout.addWidget(input_max, 2, 3)
        
        # Added actual parameter fields for input
        input_layout.addWidget(QLabel("Actual Min:"), 3, 0)
        input_actual_min = QLineEdit()
        input_actual_min.setPlaceholderText("0.0")
        input_layout.addWidget(input_actual_min, 3, 1)
        
        input_layout.addWidget(QLabel("Actual Max:"), 3, 2)
        input_actual_max = QLineEdit()
        input_actual_max.setPlaceholderText("100.0")
        input_layout.addWidget(input_actual_max, 3, 3)
        
        # Added memory fields for input
        input_layout.addWidget(QLabel("Memory Tag:"), 4, 0)
        input_memory_tag = QLineEdit()
        input_memory_tag.setPlaceholderText(f"M_Analog_In_{index+1}")
        input_layout.addWidget(input_memory_tag, 4, 1)
        
        input_layout.addWidget(QLabel("Memory Address:"), 4, 2)
        input_memory_address = QLineEdit()
        input_memory_address.setPlaceholderText(f"0.{index}")
        input_layout.addWidget(input_memory_address, 4, 3)
        
        connection_layout.addWidget(input_group)
        
        # Output section
        output_group = QFrame()
        output_layout = QGridLayout(output_group)
        output_title = QLabel("Output")
        output_title.setStyleSheet("color: green;")
        output_layout.addWidget(output_title, 0, 0, 1, 4)
        
        # Output fields
        output_layout.addWidget(QLabel("Tag Name:"), 1, 0)
        output_tag = QLineEdit()
        output_tag.setPlaceholderText(f"Analog_Out_{index+1}")
        output_layout.addWidget(output_tag, 1, 1)
        
        output_layout.addWidget(QLabel("Pin Number:"), 1, 2)
        output_pin = QLineEdit()
        output_pin.setPlaceholderText("QW64")
        output_layout.addWidget(output_pin, 1, 3)
        
        output_layout.addWidget(QLabel("Min Scale:"), 2, 0)
        output_min = QLineEdit()
        output_min.setPlaceholderText("0.0")
        output_layout.addWidget(output_min, 2, 1)
        
        output_layout.addWidget(QLabel("Max Scale:"), 2, 2)
        output_max = QLineEdit()
        output_max.setPlaceholderText("10.0")
        output_layout.addWidget(output_max, 2, 3)
        
        # Added actual parameter fields for output
        output_layout.addWidget(QLabel("Actual Min:"), 3, 0)
        output_actual_min = QLineEdit()
        output_actual_min.setPlaceholderText("0.0")
        output_layout.addWidget(output_actual_min, 3, 1)
        
        output_layout.addWidget(QLabel("Actual Max:"), 3, 2)
        output_actual_max = QLineEdit()
        output_actual_max.setPlaceholderText("100.0")
        output_layout.addWidget(output_actual_max, 3, 3)
        
        # Added memory fields for output
        output_layout.addWidget(QLabel("Memory Tag:"), 4, 0)
        output_memory_tag = QLineEdit()
        output_memory_tag.setPlaceholderText(f"M_Analog_Out_{index+1}")
        output_layout.addWidget(output_memory_tag, 4, 1)
        
        output_layout.addWidget(QLabel("Memory Address:"), 4, 2)
        output_memory_address = QLineEdit()
        output_memory_address.setPlaceholderText(f"1.{index}")
        output_layout.addWidget(output_memory_address, 4, 3)
        
        connection_layout.addWidget(output_group)
        
        # Off_Set section
        Off_Set_group = QFrame()
        Off_Set_layout = QGridLayout(Off_Set_group)
        Off_Set_title = QLabel("Off Sets")
        Off_Set_title.setStyleSheet("color: blue;")
        Off_Set_layout.addWidget(Off_Set_title, 0, 0, 1, 4)

        Off_Set_layout.addWidget(QLabel("Analog Input Offset:"), 1, 0)
        Off_Set_input = QLineEdit()
        Off_Set_input.setPlaceholderText("+/-0.3")
        Off_Set_layout.addWidget(Off_Set_input, 1, 1)
        
        Off_Set_layout.addWidget(QLabel("Analog Output Offset:"), 1, 2)
        Off_Set_output = QLineEdit()
        Off_Set_output.setPlaceholderText("+/-0.3")
        Off_Set_layout.addWidget(Off_Set_output, 1, 3)

        connection_layout.addWidget(Off_Set_group)
        
        connection_data = {
            'input_tag': input_tag,
            'input_pin': input_pin,
            'input_min': input_min,
            'input_max': input_max,
            'input_actual_min': input_actual_min,
            'input_actual_max': input_actual_max,
            'input_memory_tag': input_memory_tag,
            'input_memory_address': input_memory_address,
            'output_tag': output_tag,
            'output_pin': output_pin,
            'output_min': output_min,
            'output_max': output_max,
            'output_actual_min': output_actual_min,
            'output_actual_max': output_actual_max,
            'output_memory_tag': output_memory_tag,
            'output_memory_address': output_memory_address,
            'off_set_input': Off_Set_input,
            'off_set_output': Off_Set_output
        }
        
        return connection_frame, connection_data

    def create_analog_input_only_connection(self, index):
        """Create an analog input only connection frame with fields"""
        connection_frame = QFrame()
        connection_frame.setFrameShape(QFrame.Box)
        connection_layout = QVBoxLayout(connection_frame)
        
        connection_title = QLabel(f"Input Only Connection {index+1}")
        connection_title.setStyleSheet("font-weight: bold;")
        connection_layout.addWidget(connection_title)
        
        # Input section
        input_group = QFrame()
        input_layout = QGridLayout(input_group)
        input_title = QLabel("Input")
        input_title.setStyleSheet("color: blue;")
        input_layout.addWidget(input_title, 0, 0, 1, 4)
        
        # Input fields
        input_layout.addWidget(QLabel("Tag Name:"), 1, 0)
        input_tag = QLineEdit()
        input_tag.setPlaceholderText(f"Analog_In_Only_{index+1}")
        input_layout.addWidget(input_tag, 1, 1)
        
        input_layout.addWidget(QLabel("Pin Number:"), 1, 2)
        input_pin = QLineEdit()
        input_pin.setPlaceholderText("IW66")
        input_layout.addWidget(input_pin, 1, 3)
        
        input_layout.addWidget(QLabel("Min Scale:"), 2, 0)
        input_min = QLineEdit()
        input_min.setPlaceholderText("0.0")
        input_layout.addWidget(input_min, 2, 1)
        
        input_layout.addWidget(QLabel("Max Scale:"), 2, 2)
        input_max = QLineEdit()
        input_max.setPlaceholderText("10.0")
        input_layout.addWidget(input_max, 2, 3)
        
        # Added actual parameter fields for input
        input_layout.addWidget(QLabel("Actual Min:"), 3, 0)
        input_actual_min = QLineEdit()
        input_actual_min.setPlaceholderText("0.0")
        input_layout.addWidget(input_actual_min, 3, 1)
        
        input_layout.addWidget(QLabel("Actual Max:"), 3, 2)
        input_actual_max = QLineEdit()
        input_actual_max.setPlaceholderText("100.0")
        input_layout.addWidget(input_actual_max, 3, 3)
        
        # Added memory fields for input
        input_layout.addWidget(QLabel("Memory Tag:"), 4, 0)
        input_memory_tag = QLineEdit()
        input_memory_tag.setPlaceholderText(f"M_Analog_In_Only_{index+1}")
        input_layout.addWidget(input_memory_tag, 4, 1)
        
        input_layout.addWidget(QLabel("Memory Address:"), 4, 2)
        input_memory_address = QLineEdit()
        input_memory_address.setPlaceholderText(f"2.{index}")
        input_layout.addWidget(input_memory_address, 4, 3)
        
        connection_layout.addWidget(input_group)
        
        connection_data = {
            'input_tag': input_tag,
            'input_pin': input_pin,
            'input_min': input_min,
            'input_max': input_max,
            'input_actual_min': input_actual_min,
            'input_actual_max': input_actual_max,
            'input_memory_tag': input_memory_tag,
            'input_memory_address': input_memory_address
        }
        
        return connection_frame, connection_data

    def create_digital_input_only_connection(self, index):
        """Create a digital input only connection frame with fields"""
        connection_frame = QFrame()
        connection_frame.setFrameShape(QFrame.Box)
        connection_layout = QVBoxLayout(connection_frame)
        
        connection_title = QLabel(f"Digital Input Only {index+1}")
        connection_title.setStyleSheet("font-weight: bold;")
        connection_layout.addWidget(connection_title)
        
        # Input section
        input_group = QFrame()
        input_layout = QGridLayout(input_group)
        input_title = QLabel("Input")
        input_title.setStyleSheet("color: blue;")
        input_layout.addWidget(input_title, 0, 0, 1, 2)
        
        # Input fields
        input_layout.addWidget(QLabel("Tag Name:"), 1, 0)
        input_tag = QLineEdit()
        input_tag.setPlaceholderText(f"Digital_In_Only_{index+1}")
        input_layout.addWidget(input_tag, 1, 1)
        
        input_layout.addWidget(QLabel("Pin Number:"), 2, 0)
        input_pin = QLineEdit()
        input_pin.setPlaceholderText("I1.0")
        input_layout.addWidget(input_pin, 2, 1)
        
        # Added memory fields for input
        input_layout.addWidget(QLabel("Memory Tag:"), 3, 0)
        input_memory_tag = QLineEdit()
        input_memory_tag.setPlaceholderText(f"M_Digital_In_Only_{index+1}")
        input_layout.addWidget(input_memory_tag, 3, 1)
        
        input_layout.addWidget(QLabel("Memory Address:"), 4, 0)
        input_memory_address = QLineEdit()
        input_memory_address.setPlaceholderText(f"3.{index}")
        input_layout.addWidget(input_memory_address, 4, 1)
        
        connection_layout.addWidget(input_group)
        
        connection_data = {
            'input_tag': input_tag,
            'input_pin': input_pin,
            'input_memory_tag': input_memory_tag,
            'input_memory_address': input_memory_address
        }
        
        return connection_frame, connection_data

    def create_digital_bidirectional_connection(self, index):
        """Create a digital bidirectional connection frame with fields"""
        connection_frame = QFrame()
        connection_frame.setFrameShape(QFrame.Box)
        connection_layout = QVBoxLayout(connection_frame)
        
        connection_title = QLabel(f"Bidirectional Connection {index+1}")
        connection_title.setStyleSheet("font-weight: bold;")
        connection_layout.addWidget(connection_title)
        
        # Input section
        input_group = QFrame()
        input_layout = QGridLayout(input_group)
        input_title = QLabel("Input")
        input_title.setStyleSheet("color: blue;")
        input_layout.addWidget(input_title, 0, 0, 1, 2)
        
        # Input fields
        input_layout.addWidget(QLabel("Tag Name:"), 1, 0)
        input_tag = QLineEdit()
        input_tag.setPlaceholderText(f"Digital_In_{index+1}")
        input_layout.addWidget(input_tag, 1, 1)
        
        input_layout.addWidget(QLabel("Pin Number:"), 2, 0)
        input_pin = QLineEdit()
        input_pin.setPlaceholderText("I0.0")
        input_layout.addWidget(input_pin, 2, 1)
        
        # Added memory fields for input
        input_layout.addWidget(QLabel("Memory Tag:"), 3, 0)
        input_memory_tag = QLineEdit()
        input_memory_tag.setPlaceholderText(f"M_Digital_In_{index+1}")
        input_layout.addWidget(input_memory_tag, 3, 1)
        
        input_layout.addWidget(QLabel("Memory Address:"), 4, 0)
        input_memory_address = QLineEdit()
        input_memory_address.setPlaceholderText(f"4.{index}")
        input_layout.addWidget(input_memory_address, 4, 1)
        
        connection_layout.addWidget(input_group)
        
        # Output section
        output_group = QFrame()
        output_layout = QGridLayout(output_group)
        output_title = QLabel("Output")
        output_title.setStyleSheet("color: green;")
        output_layout.addWidget(output_title, 0, 0, 1, 2)
        
        # Output fields
        output_layout.addWidget(QLabel("Tag Name:"), 1, 0)
        output_tag = QLineEdit()
        output_tag.setPlaceholderText(f"Digital_Out_{index+1}")
        output_layout.addWidget(output_tag, 1, 1)
        
        output_layout.addWidget(QLabel("Pin Number:"), 2, 0)
        output_pin = QLineEdit()
        output_pin.setPlaceholderText("Q0.0")
        output_layout.addWidget(output_pin, 2, 1)
        
        # Added memory fields for output
        output_layout.addWidget(QLabel("Memory Tag:"), 3, 0)
        output_memory_tag = QLineEdit()
        output_memory_tag.setPlaceholderText(f"M_Digital_Out_{index+1}")
        output_layout.addWidget(output_memory_tag, 3, 1)
        
        output_layout.addWidget(QLabel("Memory Address:"), 4, 0)
        output_memory_address = QLineEdit()
        output_memory_address.setPlaceholderText(f"5.{index}")
        output_layout.addWidget(output_memory_address, 4, 1)
        
        connection_layout.addWidget(output_group)
        
        connection_data = {
            'input_tag': input_tag,
            'input_pin': input_pin,
            'input_memory_tag': input_memory_tag,
            'input_memory_address': input_memory_address,
            'output_tag': output_tag,
            'output_pin': output_pin,
            'output_memory_tag': output_memory_tag,
            'output_memory_address': output_memory_address
        }
        
        return connection_frame, connection_data

    def add_analog_input_only_connection(self):
        """Add a new analog input only connection field"""
        index = len(self.analog_input_only)
        frame, connection_data = self.create_analog_input_only_connection(index)
        
        # Get the analog input only group from fields layout
        analog_inputs_group = None
        for i in range(self.fields_layout.count()):
            item = self.fields_layout.itemAt(i)
            widget = item.widget()
            if widget and isinstance(widget, QFrame):
                title_label = widget.findChild(QLabel)
                if title_label and "Analog Input Only Connections" in title_label.text():
                    analog_inputs_group = widget
                    break
        
        if analog_inputs_group:
            # Add the new connection frame to the group layout
            group_layout = analog_inputs_group.layout()
            group_layout.addWidget(frame)
            
            # Update the title to reflect the new count
            title_label = analog_inputs_group.findChild(QLabel)
            if title_label:
                count = len(self.analog_input_only) + 1
                title_label.setText(f"Analog Input Only Connections ({count})")
            
            # Append the new connection data to the list
            self.analog_input_only.append(connection_data)
            
            # Update the spinner value to match the actual count
            self.analog_inputs_count.setValue(len(self.analog_input_only))
            
            self.log_output.append(f"Added new analog input only connection #{len(self.analog_input_only)}")
        else:
            # Create a new group if it doesn't exist
            count = 1
            analog_inputs_group = QFrame()
            analog_inputs_group.setFrameShape(QFrame.StyledPanel)
            analog_inputs_group_layout = QVBoxLayout(analog_inputs_group)
            
            analog_inputs_title = QLabel(f"Analog Input Only Connections ({count})")
            analog_inputs_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            analog_inputs_group_layout.addWidget(analog_inputs_title)
            
            # Add the new connection frame
            analog_inputs_group_layout.addWidget(frame)
            
            # Add "Add Field" button at the bottom of this group
            add_button = QPushButton("+ Add Analog Input Only")
            add_button.clicked.connect(self.add_analog_input_only_connection)
            analog_inputs_group_layout.addWidget(add_button)
            
            # Add the group to the main fields layout
            self.fields_layout.addWidget(analog_inputs_group)
            
            # Append the new connection data to the list
            self.analog_input_only.append(connection_data)
            
            # Update the spinner value to match the actual count
            self.analog_inputs_count.setValue(1)
            
            self.log_output.append("Created new analog input only connection section with 1 connection")

    def add_analog_bidirectional_connection(self):
        """Add a new analog bidirectional connection field"""
        index = len(self.analog_connections)
        frame, connection_data = self.create_analog_bidirectional_connection(index)
        
        # Get the analog bidirectional group from fields layout
        analog_group = None
        for i in range(self.fields_layout.count()):
            item = self.fields_layout.itemAt(i)
            widget = item.widget()
            if widget and isinstance(widget, QFrame):
                title_label = widget.findChild(QLabel)
                if title_label and "Analog Bidirectional Connections" in title_label.text():
                    analog_group = widget
                    break
        
        if analog_group:
            # Add the new connection frame to the group layout
            group_layout = analog_group.layout()
            # Add before the "Add Field" button which is the last widget
            group_layout.insertWidget(group_layout.count() - 1, frame)
            
            # Update the title to reflect the new count
            title_label = analog_group.findChild(QLabel)
            if title_label:
                count = len(self.analog_connections) + 1
                title_label.setText(f"Analog Bidirectional Connections ({count})")
            
            # Append the new connection data to the list
            self.analog_connections.append(connection_data)
            
            # Update the spinner value to match the actual count
            self.analog_count.setValue(len(self.analog_connections))
            
            self.log_output.append(f"Added new analog bidirectional connection #{len(self.analog_connections)}")
        else:
            # Create a new group if it doesn't exist
            count = 1
            analog_group = QFrame()
            analog_group.setFrameShape(QFrame.StyledPanel)
            analog_group_layout = QVBoxLayout(analog_group)
            
            analog_title = QLabel(f"Analog Bidirectional Connections ({count})")
            analog_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            analog_group_layout.addWidget(analog_title)
            
            # Add the new connection frame
            analog_group_layout.addWidget(frame)
            
            # Add "Add Field" button at the bottom of this group
            add_button = QPushButton("+ Add Analog Bidirectional")
            add_button.clicked.connect(self.add_analog_bidirectional_connection)
            analog_group_layout.addWidget(add_button)
            
            # Add the group to the main fields layout
            self.fields_layout.addWidget(analog_group)
            
            # Append the new connection data to the list
            self.analog_connections.append(connection_data)
            
            # Update the spinner value to match the actual count
            self.analog_count.setValue(1)
            
            self.log_output.append("Created new analog bidirectional connection section with 1 connection")

    def add_digital_input_only_connection(self):
        """Add a new digital input only connection field"""
        index = len(self.digital_input_only)
        frame, connection_data = self.create_digital_input_only_connection(index)
        
        # Get the digital input only group from fields layout
        digital_inputs_group = None
        for i in range(self.fields_layout.count()):
            item = self.fields_layout.itemAt(i)
            widget = item.widget()
            if widget and isinstance(widget, QFrame):
                title_label = widget.findChild(QLabel)
                if title_label and "Digital Input Only Connections" in title_label.text():
                    digital_inputs_group = widget
                    break
        
        if digital_inputs_group:
            # Add the new connection frame to the group layout
            group_layout = digital_inputs_group.layout()
            # Add before the "Add Field" button which is the last widget
            group_layout.insertWidget(group_layout.count() - 1, frame)
            
            # Update the title to reflect the new count
            title_label = digital_inputs_group.findChild(QLabel)
            if title_label:
                count = len(self.digital_input_only) + 1
                title_label.setText(f"Digital Input Only Connections ({count})")
            
            # Append the new connection data to the list
            self.digital_input_only.append(connection_data)
            
            # Update the spinner value to match the actual count
            self.digital_inputs_count.setValue(len(self.digital_input_only))
            
            self.log_output.append(f"Added new digital input only connection #{len(self.digital_input_only)}")
        else:
            # Create a new group if it doesn't exist
            count = 1
            digital_inputs_group = QFrame()
            digital_inputs_group.setFrameShape(QFrame.StyledPanel)
            digital_inputs_group_layout = QVBoxLayout(digital_inputs_group)
            
            digital_inputs_title = QLabel(f"Digital Input Only Connections ({count})")
            digital_inputs_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            digital_inputs_group_layout.addWidget(digital_inputs_title)
            
            # Add the new connection frame
            digital_inputs_group_layout.addWidget(frame)
            
            # Add "Add Field" button at the bottom of this group
            add_button = QPushButton("+ Add Digital Input Only")
            add_button.clicked.connect(self.add_digital_input_only_connection)
            digital_inputs_group_layout.addWidget(add_button)
            
            # Add the group to the main fields layout
            self.fields_layout.addWidget(digital_inputs_group)
            
            # Append the new connection data to the list
            self.digital_input_only.append(connection_data)
            
            # Update the spinner value to match the actual count
            self.digital_inputs_count.setValue(1)
            
            self.log_output.append("Created new digital input only connection section with 1 connection")

    def add_digital_bidirectional_connection(self):
        """Add a new digital bidirectional connection field"""
        index = len(self.digital_connections)
        frame, connection_data = self.create_digital_bidirectional_connection(index)
        
        # Get the digital bidirectional group from fields layout
        digital_group = None
        for i in range(self.fields_layout.count()):
            item = self.fields_layout.itemAt(i)
            widget = item.widget()
            if widget and isinstance(widget, QFrame):
                title_label = widget.findChild(QLabel)
                if title_label and "Digital Bidirectional Connections" in title_label.text():
                    digital_group = widget
                    break
        
        if digital_group:
            # Add the new connection frame to the group layout
            group_layout = digital_group.layout()
            # Add before the "Add Field" button which is the last widget
            group_layout.insertWidget(group_layout.count() - 1, frame)
            
            # Update the title to reflect the new count
            title_label = digital_group.findChild(QLabel)
            if title_label:
                count = len(self.digital_connections) + 1
                title_label.setText(f"Digital Bidirectional Connections ({count})")
            
            # Append the new connection data to the list
            self.digital_connections.append(connection_data)
            
            # Update the spinner value to match the actual count
            self.digital_count.setValue(len(self.digital_connections))
            
            self.log_output.append(f"Added new digital bidirectional connection #{len(self.digital_connections)}")
        else:
            # Create a new group if it doesn't exist
            count = 1
            digital_group = QFrame()
            digital_group.setFrameShape(QFrame.StyledPanel)
            digital_group_layout = QVBoxLayout(digital_group)
            
            digital_title = QLabel(f"Digital Bidirectional Connections ({count})")
            digital_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            digital_group_layout.addWidget(digital_title)
            
            # Add the new connection frame
            digital_group_layout.addWidget(frame)
            
            # Add "Add Field" button at the bottom of this group
            add_button = QPushButton("+ Add Digital Bidirectional")
            add_button.clicked.connect(self.add_digital_bidirectional_connection)
            digital_group_layout.addWidget(add_button)
            
            # Add the group to the main fields layout
            self.fields_layout.addWidget(digital_group)
            
            # Append the new connection data to the list
            self.digital_connections.append(connection_data)
            
            # Update the spinner value to match the actual count
            self.digital_count.setValue(1)
            
            self.log_output.append("Created new digital bidirectional connection section with 1 connection")

    def clear_fields(self):
        """Clear all connection fields and reset lists"""
        # Clear all widgets from fields container
        while self.fields_layout.count() > 0:
            item = self.fields_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        # Reset connection lists
        self.analog_input_only = []
        self.analog_connections = []
        self.digital_input_only = []
        self.digital_connections = []
        
        # Reset group references
        self.analog_input_only_group = None
        self.analog_connections_group = None
        self.digital_input_only_group = None
        self.digital_connections_group = None

    def process_connections(self):
        """Process the PLC connections and save configuration"""
        try:
            # Verify output path is provided
            output_path = self.output_path.text()
            if not output_path:
                QMessageBox.warning(self, "Warning", "Please specify an output path.")
                return
            
            # Create lists to store connection data
            list_analog_input_only = []
            list_analog_connections = []
            list_digital_input_only = []
            list_digital_connections = []
            
            # Process analog input only connections
            for conn in self.analog_input_only:
                connection_data = [
                    conn['input_tag'].text() or conn['input_tag'].placeholderText(),
                    conn['input_pin'].text() or conn['input_pin'].placeholderText(),
                    conn['input_min'].text() or conn['input_min'].placeholderText(),
                    conn['input_max'].text() or conn['input_max'].placeholderText(),
                    conn['input_actual_min'].text() or conn['input_actual_min'].placeholderText(),
                    conn['input_actual_max'].text() or conn['input_actual_max'].placeholderText(),
                    conn['input_memory_tag'].text() or conn['input_memory_tag'].placeholderText(),
                    conn['input_memory_address'].text() or conn['input_memory_address'].placeholderText()
                ]
                list_analog_input_only.append(connection_data)
            
            # Process analog bidirectional connections
            for conn in self.analog_connections:
                connection_data = [
                    conn['input_tag'].text() or conn['input_tag'].placeholderText(),
                    conn['input_pin'].text() or conn['input_pin'].placeholderText(),
                    conn['input_min'].text() or conn['input_min'].placeholderText(),
                    conn['input_max'].text() or conn['input_max'].placeholderText(),
                    conn['input_actual_min'].text() or conn['input_actual_min'].placeholderText(),
                    conn['input_actual_max'].text() or conn['input_actual_max'].placeholderText(),
                    conn['output_tag'].text() or conn['output_tag'].placeholderText(),
                    conn['output_pin'].text() or conn['output_pin'].placeholderText(),
                    conn['output_min'].text() or conn['output_min'].placeholderText(),
                    conn['output_max'].text() or conn['output_max'].placeholderText(),
                    conn['output_actual_min'].text() or conn['output_actual_min'].placeholderText(),
                    conn['output_actual_max'].text() or conn['output_actual_max'].placeholderText(),
                    conn['off_set_input'].text() or conn['off_set_input'].placeholderText(),
                    conn['off_set_output'].text() or conn['off_set_output'].placeholderText(),
                    conn['input_memory_tag'].text() or conn['input_memory_tag'].placeholderText(),
                    conn['input_memory_address'].text() or conn['input_memory_address'].placeholderText(),
                    conn['output_memory_tag'].text() or conn['output_memory_tag'].placeholderText(),
                    conn['output_memory_address'].text() or conn['output_memory_address'].placeholderText()
                ]
                list_analog_connections.append(connection_data)
            
            # Process digital input only connections
            for conn in self.digital_input_only:
                connection_data = [
                    conn['input_tag'].text() or conn['input_tag'].placeholderText(),
                    conn['input_pin'].text() or conn['input_pin'].placeholderText(),
                    conn['input_memory_tag'].text() or conn['input_memory_tag'].placeholderText(),
                    conn['input_memory_address'].text() or conn['input_memory_address'].placeholderText()
                ]
                list_digital_input_only.append(connection_data)
            
            # Process digital bidirectional connections
            for conn in self.digital_connections:
                connection_data = [
                    conn['input_tag'].text() or conn['input_tag'].placeholderText(),
                    conn['input_pin'].text() or conn['input_pin'].placeholderText(),
                    conn['input_memory_tag'].text() or conn['input_memory_tag'].placeholderText(),
                    conn['input_memory_address'].text() or conn['input_memory_address'].placeholderText(),
                    conn['output_tag'].text() or conn['output_tag'].placeholderText(),
                    conn['output_pin'].text() or conn['output_pin'].placeholderText(),
                    conn['output_memory_tag'].text() or conn['output_memory_tag'].placeholderText(),
                    conn['output_memory_address'].text() or conn['output_memory_address'].placeholderText()
                ]
                list_digital_connections.append(connection_data)
            
            # Save all connection data to the specified file
            config_data = [
                list_analog_input_only,
                list_analog_connections,
                list_digital_input_only,
                list_digital_connections
            ]
            
            with open(output_path, 'wb') as f:
                pickle.dump(config_data, f)
            
            self.log_output.append(f"Successfully saved PLC configuration to {output_path}")
            self.log_output.append(f"Configuration contains: {len(list_analog_input_only)} analog input only, {len(list_analog_connections)} analog bidirectional, {len(list_digital_input_only)} digital input only, {len(list_digital_connections)} digital bidirectional connections.")
            
            # Test PLC connection
            self.test_plc_connection()
            
        except Exception as e:
            self.log_output.append(f"Error processing connections: {str(e)}")
            QMessageBox.critical(self, "Error", f"Error processing connections: {str(e)}")

    def test_plc_connection(self):
        """Test the connection to the PLC"""
        try:
            self.log_output.append(f"Attempting to connect to PLC at {self.PLC_IP}...")
            
            # Connect to the PLC
            self.plc.connect(self.PLC_IP, self.RACK, self.SLOT)
            
            if self.plc.get_connected():
                self.log_output.append(f"Successfully connected to PLC at {self.PLC_IP}")
                
                # Read PLC info
                info = self.plc.get_cpu_info()
                self.log_output.append(f"PLC Info: {info}")
                
                # Disconnect from PLC
                self.plc.disconnect()
                self.log_output.append("Disconnected from PLC")
            else:
                self.log_output.append("Failed to connect to PLC")
        except Exception as e:
            self.log_output.append(f"Error connecting to PLC: {str(e)}")

    def create_connection_fields(self):
        """Create connection fields based on the specified counts"""
        # Clear any existing fields
        self.clear_fields()
        
        num_analog_inputs = self.analog_inputs_count.value()
        num_analog = self.analog_count.value()
        num_digital_inputs = self.digital_inputs_count.value()
        num_digital = self.digital_count.value()
        
        if num_analog_inputs == 0 and num_analog == 0 and num_digital_inputs == 0 and num_digital == 0:
            QMessageBox.warning(self, "Warning", "Please enter at least one connection.")
            return
        
        # Create analog input only fields
        if num_analog_inputs > 0 or True:  # Always create the group even if count is 0
            analog_inputs_group = QFrame()
            analog_inputs_group.setFrameShape(QFrame.StyledPanel)
            analog_inputs_group_layout = QVBoxLayout(analog_inputs_group)
            
            analog_inputs_title = QLabel(f"Analog Input Only Connections ({num_analog_inputs})")
            analog_inputs_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            analog_inputs_group_layout.addWidget(analog_inputs_title)
            
            # Create fields for existing analog input connections
            for i in range(num_analog_inputs):
                frame, connection_data = self.create_analog_input_only_connection(i)
                analog_inputs_group_layout.addWidget(frame)
                self.analog_input_only.append(connection_data)
            
            # Add button to add new analog input only connection
            add_analog_input_button = QPushButton("+ Add Analog Input Only")
            add_analog_input_button.clicked.connect(self.add_analog_input_only_connection)
            analog_inputs_group_layout.addWidget(add_analog_input_button)
            
            self.fields_layout.addWidget(analog_inputs_group)
            self.analog_input_only_group = analog_inputs_group
        
        # Create analog bidirectional connection fields
        if num_analog > 0 or True:  # Always create the group even if count is 0
            analog_group = QFrame()
            analog_group.setFrameShape(QFrame.StyledPanel)
            analog_group_layout = QVBoxLayout(analog_group)
            
            analog_title = QLabel(f"Analog Bidirectional Connections ({num_analog})")
            analog_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            analog_group_layout.addWidget(analog_title)
            
            # Create fields for existing analog bidirectional connections
            for i in range(num_analog):
                frame, connection_data = self.create_analog_bidirectional_connection(i)
                analog_group_layout.addWidget(frame)
                self.analog_connections.append(connection_data)
            
            # Add button to add new analog bidirectional connection
            add_analog_button = QPushButton("+ Add Analog Bidirectional")
            add_analog_button.clicked.connect(self.add_analog_bidirectional_connection)
            analog_group_layout.addWidget(add_analog_button)
            
            self.fields_layout.addWidget(analog_group)
            self.analog_connections_group = analog_group
        
        # Create digital input only fields
        if num_digital_inputs > 0 or True:  # Always create the group even if count is 0
            digital_inputs_group = QFrame()
            digital_inputs_group.setFrameShape(QFrame.StyledPanel)
            digital_inputs_group_layout = QVBoxLayout(digital_inputs_group)
            
            digital_inputs_title = QLabel(f"Digital Input Only Connections ({num_digital_inputs})")
            digital_inputs_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            digital_inputs_group_layout.addWidget(digital_inputs_title)
            
            # Create fields for existing digital input connections
            for i in range(num_digital_inputs):
                frame, connection_data = self.create_digital_input_only_connection(i)
                digital_inputs_group_layout.addWidget(frame)
                self.digital_input_only.append(connection_data)
            
            # Add button to add new digital input only connection
            add_digital_input_button = QPushButton("+ Add Digital Input Only")
            add_digital_input_button.clicked.connect(self.add_digital_input_only_connection)
            digital_inputs_group_layout.addWidget(add_digital_input_button)
            
            self.fields_layout.addWidget(digital_inputs_group)
            self.digital_input_only_group = digital_inputs_group
        
        # Create digital bidirectional connection fields
        if num_digital > 0 or True:  # Always create the group even if count is 0
            digital_group = QFrame()
            digital_group.setFrameShape(QFrame.StyledPanel)
            digital_group_layout = QVBoxLayout(digital_group)
            
            digital_title = QLabel(f"Digital Bidirectional Connections ({num_digital})")
            digital_title.setStyleSheet("font-weight: bold; font-size: 12px;")
            digital_group_layout.addWidget(digital_title)
            
            # Create fields for existing digital bidirectional connections
            for i in range(num_digital):
                frame, connection_data = self.create_digital_bidirectional_connection(i)
                digital_group_layout.addWidget(frame)
                self.digital_connections.append(connection_data)
            
            # Add button to add new digital bidirectional connection
            add_digital_button = QPushButton("+ Add Digital Bidirectional")
            add_digital_button.clicked.connect(self.add_digital_bidirectional_connection)
            digital_group_layout.addWidget(add_digital_button)
            
            self.fields_layout.addWidget(digital_group)
            self.digital_connections_group = digital_group
        
        # Show the scroll area and process button
        self.scroll_area.setVisible(True)
        self.process_button.setVisible(True)
        
        # Log message
        self.log_output.append(f"Created connection fields: {num_analog_inputs} analog input only, {num_analog} analog bidirectional, {num_digital_inputs} digital input only, {num_digital} digital bidirectional.")