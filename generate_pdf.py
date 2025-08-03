#!/usr/bin/env python3
"""
Script para convertir el informe Markdown a PDF
"""

import markdown2
from weasyprint import HTML, CSS
import os
from datetime import datetime

def markdown_to_pdf(markdown_file, pdf_file):
    """
    Convierte un archivo Markdown a PDF
    """
    try:
        # Leer el archivo Markdown
        with open(markdown_file, 'r', encoding='utf-8') as f:
            markdown_content = f.read()
        
        # Convertir Markdown a HTML
        html_content = markdown2.markdown(
            markdown_content,
            extras=['tables', 'fenced-code-blocks', 'code-friendly']
        )
        
        # Crear HTML completo con estilos CSS
        full_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Detector de Objetos con YOLO - Informe Técnico</title>
            <style>
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    line-height: 1.6;
                    margin: 40px;
                    color: #333;
                }}
                
                h1 {{
                    color: #2c3e50;
                    border-bottom: 3px solid #3498db;
                    padding-bottom: 10px;
                }}
                
                h2 {{
                    color: #34495e;
                    border-bottom: 2px solid #ecf0f1;
                    padding-bottom: 5px;
                    margin-top: 30px;
                }}
                
                h3 {{
                    color: #7f8c8d;
                    margin-top: 25px;
                }}
                
                h4 {{
                    color: #95a5a6;
                    margin-top: 20px;
                }}
                
                code {{
                    background-color: #f8f9fa;
                    padding: 2px 4px;
                    border-radius: 3px;
                    font-family: 'Courier New', monospace;
                }}
                
                pre {{
                    background-color: #f8f9fa;
                    padding: 15px;
                    border-radius: 5px;
                    border-left: 4px solid #3498db;
                    overflow-x: auto;
                }}
                
                table {{
                    border-collapse: collapse;
                    width: 100%;
                    margin: 20px 0;
                }}
                
                th, td {{
                    border: 1px solid #ddd;
                    padding: 8px;
                    text-align: left;
                }}
                
                th {{
                    background-color: #3498db;
                    color: white;
                }}
                
                tr:nth-child(even) {{
                    background-color: #f2f2f2;
                }}
                
                .highlight {{
                    background-color: #fff3cd;
                    padding: 10px;
                    border-radius: 5px;
                    border-left: 4px solid #ffc107;
                }}
                
                .success {{
                    background-color: #d4edda;
                    padding: 10px;
                    border-radius: 5px;
                    border-left: 4px solid #28a745;
                }}
                
                .info {{
                    background-color: #d1ecf1;
                    padding: 10px;
                    border-radius: 5px;
                    border-left: 4px solid #17a2b8;
                }}
                
                .warning {{
                    background-color: #fff3cd;
                    padding: 10px;
                    border-radius: 5px;
                    border-left: 4px solid #ffc107;
                }}
                
                blockquote {{
                    border-left: 4px solid #3498db;
                    margin: 0;
                    padding-left: 20px;
                    color: #7f8c8d;
                }}
                
                ul, ol {{
                    padding-left: 20px;
                }}
                
                li {{
                    margin: 5px 0;
                }}
                
                .emoji {{
                    font-size: 1.2em;
                }}
                
                @page {{
                    size: A4;
                    margin: 2cm;
                }}
                
                .page-break {{
                    page-break-before: always;
                }}
            </style>
        </head>
        <body>
            {html_content}
        </body>
        </html>
        """
        
        # Crear PDF
        HTML(string=full_html).write_pdf(pdf_file)
        
        print(f"✅ PDF generado exitosamente: {pdf_file}")
        return True
        
    except Exception as e:
        print(f"❌ Error generando PDF: {e}")
        return False

def main():
    """
    Función principal
    """
    print("📄 GENERADOR DE PDF - INFORME YOLO")
    print("=" * 40)
    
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
    success = markdown_to_pdf(markdown_file, pdf_file)
    
    if success:
        print(f"\n🎉 ¡PDF generado exitosamente!")
        print(f"📁 Ubicación: {os.path.abspath(pdf_file)}")
        print(f"📏 Tamaño: {os.path.getsize(pdf_file) / 1024:.1f} KB")
    else:
        print("\n❌ Error en la generación del PDF")

if __name__ == "__main__":
    main() 