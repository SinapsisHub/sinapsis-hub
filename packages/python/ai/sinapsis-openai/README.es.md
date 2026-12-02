<h1 align="center"><br/><a href="https://sinapsis.tech/"><img alt="" src="https://github.com/Sinapsis-AI/brand-resources/blob/main/sinapsis_logo/4x/logo.png?raw=true" width="300"/></a><br/>Sinapsis OpenAI
<br/></h1>

<h4 align="center">Plantillas para la integración perfecta con las potentes API de OpenAI</h4>

<p align="center"><a href="#installation">🐍 Instalación</a> •
<a href="#features"> 🚀 Características</a> •
<a href="#example"> 📚 Ejemplo de uso</a> •
<a href="#webapp"> 🌐 Aplicación Web</a> •
<a href="#documentation">📙 Documentación</a> •
<a href="#license"> 🔍 Licencia </a></p>

<p><strong>Sinapsis OpenAI</strong> proporciona una implementación potente y flexible para aprovechar las API de OpenAI. Permite a los usuarios configurar y ejecutar fácilmente varias tareas de IA, incluyendo las terminaciones de chat, procesamiento de audio y generación de imágenes/editar.</p>

<h2 id="installation"> 🐍 Instalación </h2>

<p>Instala el administrador de tu paquete de elección. Alentamos el uso de <code>uv</code></p>

<p>Ejemplo con <code>uv</code>:</p>

<p><pre><code class="bash language-bash">  uv pip install sinapsis-openai --extra-index-url https://pypi.sinapsis.tech
</code></pre><p>o con solo <code>pip</code>:</p><pre><code class="bash language-bash">  pip install sinapsis-openai --extra-index-url https://pypi.sinapsis.tech
</code></pre><h2 id="features">🚀 Características</h2><h3>Plantillas apoyadas</h3><p>Este módulo incluye múltiples plantillas adaptadas para diferentes tareas de OpenAI:</p><ul><li><strong>OpenAIChatWrapper</strong>: Permite completar el chat usando OpenAI API de chat, soportando modelos como GPT-4 y GPT-3.5-turbo.</li><li><strong>OpenAIAudioTranslationWrapper</strong>: Traduce audio al texto en otro idioma usando modelos Whisper.</li><li><strong>OpenAIAudioTranscripciónWrapper</strong>: Convierte la entrada de audio en texto, soportando múltiples idiomas y archivos de audio largos.</li><li><strong>OpenAIAudioCreationWrapper</strong>: Genera audio de texto usando síntesis de discursos con múltiples opciones de voz.</li><li><strong>OpenAIImageCreationWrapper</strong>: Crea imágenes de los prompts de texto usando modelos DALL-E, con tamaños y formatos configurables.</li><li><strong>OpenAIImageEditionWrapper</strong>: Edita imágenes usando la API de edición de imágenes de OpenAI, soportando inpainaciones y variaciones.</li></ul><blockquote><p>[! TIP]
Usar comando CLI <code>sinapsis info --all-template-names</code> para mostrar una lista con todos los nombres disponibles de Plantillas instalados con Sinapsis OpenAI.</p></blockquote><p><details><summary><strong><span style="font-size: 1.25em;">Atributos generales</span></strong></summary></details></p><p>Todas las plantillas comparten el siguiente atributo:</p><ul><li><strong><code>model</code></strong>: Determina qué modelo utilizar dependiendo de la tarea elegida.</li><li><strong><code>openai_init</code></strong>: Diccionario de atributos relacionados con los argumentos del método OpenAI cliente. Asegurar que los valores se asignan correctamente según el funcionario <a href="https://platform.openai.com/docs/overview">Documentación de OpenAI</a>.</li></ul><p><details><summary><strong><span style="font-size: 1.25em;">Atributos específicos</span></strong></summary></details></p><p>Hay algunos atributos específicos a las plantillas utilizadas:</p><ul><li><code>OpenAIChatWrapper</code> tiene un atributo adicional:<ul><li><strong><code>create</code> (dicta, opcional)</strong>: Diccionario de atributos relacionados con los argumentos del OpenAI crear método. Asegurar que los valores se asignan correctamente según el funcionario <a href="https://platform.openai.com/docs/api-reference/chat/create">Documentación de chat de OpenAI</a>.</li></ul></li><li><code>OpenAIAudioTranslationWrapper</code> tiene un atributo adicional:<ul><li><strong><code>create</code> (dicta, opcional)</strong>: Diccionario de atributos relacionados con los argumentos del OpenAI crear método. Asegurar que los valores se asignan correctamente según el funcionario <a href="https://platform.openai.com/docs/api-reference/audio/createTranslation">Documentación de audio OpenAI</a>.</li></ul></li><li><code>OpenAIAudioTranscriptionWrapper</code> tiene dos atributos adicionales:<ul><li><strong><code>create</code> (dicta, opcional)</strong>: Diccionario de atributos relacionados con los argumentos del OpenAI crear método. Asegurar que los valores se asignan correctamente según el funcionario <a href="https://platform.openai.com/docs/api-reference/audio/createTranscription">Documentación de audio OpenAI</a>.</li></ul></li><li><code>OpenAIAudioCreationWrapper</code> tiene dos atributos adicionales:<ul><li><strong><code>output_dir</code> (str, opcional)</strong>: Ruta relativa donde se guardará el archivo de salida de audio binario. Defaults to <code>openai/openai_audio.mp4</code>.</li><li><strong><code>create</code> (dicta, opcional)</strong>: Diccionario de atributos relacionados con los argumentos del OpenAI crear método. Asegurar que los valores se asignan correctamente según el funcionario <a href="https://platform.openai.com/docs/api-reference/audio/createSpeech">Documentación de audio OpenAI</a>.</li></ul></li><li><code>OpenAIImageCreationWrapper</code> tiene dos atributos adicionales:<ul><li><strong><code>response_format</code> (Literal, opcional)</strong>: Especifica el formato de la respuesta de la API. Defaults to <code>url</code>.</li><li><strong><code>generate</code> (dicta, opcional)</strong>: Diccionario de atributos relacionados con los argumentos del OpenAI generar método. Asegurar que los valores se asignan correctamente según el funcionario <a href="https://platform.openai.com/docs/api-reference/images/create">Documentación de imagen de OpenAI</a>.</li></ul></li><li><code>OpenAIImageEditionWrapper</code> tiene tres atributos adicionales:<ul><li><strong><code>path_to_mask</code> (str, opcional)</strong>: Carril de archivo a una imagen de máscara.</li><li><strong><code>path_to_image</code> (estr, requerido)</strong>: La ruta del archivo de la imagen original a editar. Se espera que la imagen esté en <code>png</code> formato.</li><li><strong><code>edit</code> (dicta, opcional)</strong>: Diccionario de atributos relacionados con los argumentos del método de edición OpenAI. Asegurar que los valores se asignan correctamente según el funcionario <a href="https://platform.openai.com/docs/api-reference/images/createEdit">Documentación de imagen de OpenAI</a>.</li></ul></li></ul><p></p><blockquote><p>[! TIP]
Usar comando CLI <code>sinapsis info --example-template-config TEMPLATE_NAME</code> para producir un ejemplo Agente config para la Plantilla especificado en <strong><em>TEMPLATE<em>NAME</em></strong>.</p></blockquote><p>Por ejemplo, <strong><em>OpenAIImageCreationWrapper</em></strong> uso <code>sinapsis info --example-template-config OpenAIImageCreationWrapper</code> para producir un config de ejemplo como:</p><pre><code class="yaml language-yaml">agent:
  name: my_test_agent
templates:
- template_name: InputTemplate
  class_name: InputTemplate
  attributes: {}
- template_name: OpenAIImageCreationWrapper
  class_name: OpenAIImageCreationWrapper
  template_input: InputTemplate
  attributes:
    model: 'dall-e-3'
    response_format: url
    openai_init:
      api_key: null
      organization: null
      project: null
      base_url: null
      websocket_base_url: null
      timeout: 2
      max_retries: 2
      default_headers: null
      default_query: null
      http_client: null
    generate:
      n: 1
      quality: 'standard'
      size: '256x256'
      style: 'vivid'
      user: 'my user'
      extra_headers: null
      extra_query: null
      extra_body: null
      timeout: 2
</code></pre><h2 id="example">📚 Ejemplo de uso</h2><p>A continuación se muestra un ejemplo de configuración YAML para las terminaciones de chat utilizando el GPT-4 de OpenAI. En este ejemplo, definimos un agente llamado mi<em>prueba</em>agente y configurar una plantilla de chat para procesar una entrada de texto ("¿Qué es AI?"). La plantilla de chat utiliza GPT-4 con una temperatura de 0.2 y limita la respuesta a un máximo de 60 fichas de terminación. Las variables ambientales se utilizan para la autenticación de API.</p><p><details><summary><strong><span style="font-size: 1.4em;">Config</span></strong></summary></details></p><pre><code class="yaml language-yaml">agent:
  name: my_test_agent
  description: "Chat example"

templates:

- template_name: InputTemplate
  class_name: InputTemplate
  attributes: {}

- template_name: TextInput
  class_name: TextInput
  template_input: InputTemplate
  attributes:
    text : What is AI?

- template_name: OpenAIChat
  class_name: OpenAIChatWrapper
  template_input: TextInput
  attributes:
    model : gpt-4
    openai_init: {}
    create:
      temperature: 0.2
      max_completion_tokens: 60
</code></pre><p>Esta configuración define un <strong>Agente</strong> y una secuencia de <strong>plantillas</strong> crear una finalización de chat usando OpenAI GPT-4.</p><blockquote><p>[! IMPORTANTE]
Atributos especificados <code>*_init</code> llaves (por ejemplo, <code>openai_init</code>) corresponde directamente a los parámetros de cliente de OpenAi, mientras que los que están bajo los <code>create</code> se asocian directamente a los argumentos esperados en el método de creación. Asegurar que los valores se asignan correctamente según el funcionario <a href="https://platform.openai.com/docs/overview">Documentación de OpenAI</a>.</p><p>La plantilla TextInput corresponde a <a href="https://github.com/Sinapsis-AI/sinapsis-data-tools/tree/main/packages/sinapsis_data_readers">sinapsis-data-readers</a>. Si desea utilizar el ejemplo, asegúrate de instalar el paquete.</p></blockquote><p>Para ejecutar el config, utilice el CLI:</p><pre><code class="bash language-bash">sinapsis run name_of_config.yml
</code></pre><h2 id="webapp">🌐 Aplicación Web</h2><p>La aplicación web proporciona una interfaz sencilla para generar imágenes utilizando el DALL-E de OpenAI 3. Simplemente ingrese su mensaje de texto, y la aplicación creará y mostrará la imagen generada.</p><blockquote><p>[! IMPORTANTE]
Para ejecutar la aplicación primero necesitas clonar este repositorio:</p></blockquote><pre><code class="bash language-bash">git clone git@github.com:Sinapsis-ai/sinapsis-openai.git
cd sinapsis-openai
</code></pre><blockquote><p>[! NOTA]
Si desea habilitar el intercambio de aplicaciones externas en Gradio, <code>export GRADIO_SHARE_APP=True</code></p><p>[! IMPORTANTE]
Necesitas establecer tu clave de API de OpenAI, <code>export OPENAI_API_KEY="your-api-key-here"</code></p><p>[! TIP]
Para utilizar diferentes prompts, modifique el atributo de texto en la plantilla TextInput dentro del archivo de configuración <code>config_image_creation.yaml</code> bajo src/sinapsis</em>openai/configs. Por ejemplo:</p></blockquote><pre><code class="yaml language-yaml">- template_name: TextInput
  class_name: TextInput
  template_input: InputTemplate
  attributes:
    text: "Your new prompt here"
</code></pre><p><details><summary id="uv"><strong><span style="font-size: 1.4em;">🐳 Docker</span></strong></summary></details></p><p><strong>IMPORTANTE</strong> Esta imagen del docker depende de la sinapsis: imagen de fondo. Por favor consulte las instrucciones de <a href="https://github.com/Sinapsis-ai/sinapsis?tab=readme-ov-file#docker">sinapsis</a>  para construir con Docker.</p><ol><li><strong>Construir la imagen sinapsis-openai</strong>:</li></ol><pre><code class="bash language-bash">docker compose -f docker/compose.yaml build
</code></pre><ol start="2"><li><strong>Iniciar el contenedor de aplicaciones</strong>:</li></ol><pre><code class="bash language-bash">docker compose -f docker/compose_apps.yaml up sinapsis-openai-gradio -d
</code></pre><ol start="3"><li><strong>Compruebe el estado</strong>:</li></ol><pre><code class="bash language-bash">docker logs -f sinapsis-openai-gradio
</code></pre><ol start="3"><li>Los registros mostrarán la URL para acceder a la aplicación web, por ejemplo:</li></ol><p>NOTA: La url puede ser diferente, comprobar la salida de los registros</p><pre><code class="bash language-bash">Running on local URL:  http://127.0.0.1:7860
</code></pre><ol start="4"><li>Para detener la aplicación:</li></ol><pre><code class="bash language-bash">docker compose -f docker/compose_apps.yaml down
</code></pre><p></p><p><details><summary id="uv"><strong><span style="font-size: 1.4em;">💻 UV</span></strong></summary></details></p><p>Para ejecutar la aplicación web utilizando el administrador de paquetes <code>uv</code> , por favor:</p><ol><li><strong>Crear el entorno virtual y sincronizar las dependencias</strong>:</li></ol><pre><code class="bash language-bash">uv sync --frozen
</code></pre><ol start="2"><li><strong>Instalar la rueda</strong>:</li></ol><pre><code class="bash language-bash">uv pip install sinapsis-openai[all] --extra-index-url https://pypi.sinapsis.tech
</code></pre><ol start="3"><li><strong>Activar el medio ambiente</strong>:</li></ol><pre><code class="bash language-bash">source .venv/bin/activate
</code></pre><ol start="4"><li><strong>Ejecuta la aplicación web</strong>:</li></ol><pre><code class="bash language-bash">python webapps/image_creation.py
</code></pre><ol start="5"><li><strong>El terminal mostrará la URL para acceder a la aplicación web, por ejemplo.</strong>:</li></ol><p>NOTA: La url puede ser diferente, comprobar la salida de la terminal</p><pre><code class="bash language-bash">Running on local URL:  http://127.0.0.1:7860
</code></pre><p></p><h2 id="documentation">📙 Documentación</h2><p>Documentación para este y otros paquetes de sinapsis está disponible en la <a href="https://docs.sinapsis.tech/docs">web de sinapsis</a></p><p>Tutoriales para diferentes proyectos dentro de sinapsis están disponibles en <a href="https://docs.sinapsis.tech/tutorials">la página de tutoriales de sinapsis</a></p><h2 id="license">🔍 Licencia</h2><p>Este proyecto está licenciado bajo la licencia AGPLv3, que fomenta la colaboración abierta y el intercambio. Para más detalles, consulte el <a href="LICENSE">LICENSE</a> archivo.</p><p>Para uso comercial, consulte nuestra página <a href="https://sinapsis.tech">Sitio web de Sinapsis</a> para información sobre la obtención de una licencia comercial.</p></p>
