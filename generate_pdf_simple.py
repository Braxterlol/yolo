#!/usr/bin/env python3
"""
Script simple para convertir el informe Markdown a PDF usando reportlab
"""

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
import os
from datetime import datetime
import re

def create_pdf_from_markdown(markdown_file, pdf_file):
    """
    Crea un PDF desde un archivo Markdown usando reportlab
    """
    try:
        # Leer el archivo Markdown
        with open(markdown_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Crear documento PDF
        doc = SimpleDocTemplate(pdf_file, pagesize=A4)
        story = []
        
        # Estilos
        styles = getSampleStyleSheet()
        
        # Estilos personalizados
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            textColor=colors.darkblue,
            alignment=TA_CENTER
        )
        
        heading1_style = ParagraphStyle(
            'CustomHeading1',
            parent=styles['Heading1'],
            fontSize=18,
            spaceAfter=12,
            spaceBefore=20,
            textColor=colors.darkblue
        )
        
        heading2_style = ParagraphStyle(
            'CustomHeading2',
            parent=styles['Heading2'],
            fontSize=14,
            spaceAfter=8,
            spaceBefore=15,
            textColor=colors.darkgreen
        )
        
        heading3_style = ParagraphStyle(
            'CustomHeading3',
            parent=styles['Heading3'],
            fontSize=12,
            spaceAfter=6,
            spaceBefore=10,
            textColor=colors.darkred
        )
        
        normal_style = ParagraphStyle(
            'CustomNormal',
            parent=styles['Normal'],
            fontSize=10,
            spaceAfter=6,
            alignment=TA_JUSTIFY
        )
        
        code_style = ParagraphStyle(
            'CustomCode',
            parent=styles['Normal'],
            fontSize=9,
            fontName='Courier',
            leftIndent=20,
            spaceAfter=6,
            backColor=colors.lightgrey
        )
        
        # Procesar contenido
        lines = content.split('\n')
        i = 0
        
        while i < len(lines):
            line = lines[i].strip()
            
            # Título principal
            if line.startswith('# ') and 'Índice' not in line:
                title = line[2:].strip()
                story.append(Paragraph(title, title_style))
                story.append(Spacer(1, 20))
            
            # Encabezados H1
            elif line.startswith('## ') and not line.startswith('### '):
                heading = line[3:].strip()
                story.append(Paragraph(heading, heading1_style))
                story.append(Spacer(1, 10))
            
            # Encabezados H2
            elif line.startswith('### '):
                heading = line[4:].strip()
                story.append(Paragraph(heading, heading2_style))
                story.append(Spacer(1, 8))
            
            # Encabezados H3
            elif line.startswith('#### '):
                heading = line[5:].strip()
                story.append(Paragraph(heading, heading3_style))
                story.append(Spacer(1, 6))
            
            # Líneas en blanco
            elif line == '':
                story.append(Spacer(1, 6))
            
            # Listas
            elif line.startswith('- ') or line.startswith('• '):
                item = line[2:].strip()
                story.append(Paragraph(f"• {item}", normal_style))
            
            # Código
            elif line.startswith('```'):
                # Buscar el final del bloque de código
                code_lines = []
                i += 1
                while i < len(lines) and not lines[i].strip().startswith('```'):
                    code_lines.append(lines[i])
                    i += 1
                
                if code_lines:
                    code_text = '\n'.join(code_lines)
                    story.append(Paragraph(f"<code>{code_text}</code>", code_style))
            
            # Tablas
            elif '|' in line and line.count('|') > 1:
                # Procesar tabla
                table_data = []
                while i < len(lines) and '|' in lines[i]:
                    row = [cell.strip() for cell in lines[i].split('|')[1:-1]]
                    table_data.append(row)
                    i += 1
                
                if table_data:
                    # Crear tabla
                    table = Table(table_data)
                    table.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                        ('FONTSIZE', (0, 0), (-1, 0), 10),
                        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                        ('GRID', (0, 0), (-1, -1), 1, colors.black)
                    ]))
                    story.append(table)
                    story.append(Spacer(1, 12))
                continue
            
            # Texto normal
            elif line and not line.startswith('---'):
                # Procesar texto con formato básico
                processed_line = line
                
                # Convertir **texto** a <b>texto</b>
                processed_line = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', processed_line)
                
                # Convertir *texto* a <i>texto</i>
                processed_line = re.sub(r'\*(.*?)\*', r'<i>\1</i>', processed_line)
                
                # Convertir `código` a <code>código</code>
                processed_line = re.sub(r'`(.*?)`', r'<code>\1</code>', processed_line)
                
                story.append(Paragraph(processed_line, normal_style))
            
            i += 1
        
        # Construir PDF
        doc.build(story)
        
        print(f"✅ PDF generado exitosamente: {pdf_file}")
        return True
        
    except Exception as e:
        print(f"❌ Error generando PDF: {e}")
        return False

def main():
    """
    Función principal
    """
    print("📄 GENERADOR DE PDF SIMPLE - INFORME YOLO")
    print("=" * 45)
    
    # Archivos
    markdown_file = "Informe_Detector_YOLO.md"
    pdf_file = f"Informe_Detector_YOLO_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    
    # Verificar que existe el archivo Markdown
    if not os.path.exists(markdown_file):
        print(f"❌ No se encontró el archivo: {markdown_file}")
        return
    
    print(f"📖 Archivo Markdown: {markdown_file}")
    print(f"📄 Archivo PDF: {pdf_file}")
    print("\n🔄 Generando PDF...")
    
    # Generar PDF
    success = create_pdf_from_markdown(markdown_file, pdf_file)
    
    if success:
        print(f"\n🎉 ¡PDF generado exitosamente!")
        print(f"📁 Ubicación: {os.path.abspath(pdf_file)}")
        print(f"📏 Tamaño: {os.path.getsize(pdf_file) / 1024:.1f} KB")
    else:
        print("\n❌ Error en la generación del PDF")

if __name__ == "__main__":
    main() 