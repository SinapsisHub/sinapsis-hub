<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis Framework Converter
<br>
</h1>

<h3 align="center">Convierta, optimice y cuantice modelos para diferentes dispositivos.</h3>

[Documentación](https://docs.sinapsis.tech/docs/latest) · [Tutoriales](https://docs.sinapsis.tech/docs/latest/tutorials) · [Discord](https://discord.gg/uuBqQqu2vS)

> **Versión alfa:** destinada a evaluación y pruebas de integración, no a producción.

Paquete de conversión, cuantización y optimización de modelos con Python 3.13+ y Sinapsis 1.x. Instale únicamente el extra necesario para su conversión; la inferencia de producción utiliza paquetes independientes.

```bash
uv pip install --prerelease allow 'sinapsis-framework-converter[llm-compressor]==1.0.0a1'
```

Las Templates producen FilePackets con rutas locales a los artefactos; los resultados diagnósticos son suplementarios. La ejecución de agentes utiliza sinx, no un ejecutor propio. Los ejemplos, comandos de instalación, preparación de modelos reales y matriz de pruebas se detallan en el [README principal](README.md). 

Para preparar gráficos ONNX FP16/BF16 o cuantizados INT8/FP8, use el extra independiente `modelopt-onnx` y las Templates `ONNXModelAutoCaster` y `ONNXModelOptQuantizer`. La cuantización requiere datos locales representativos; FP8 queda pendiente de validación en hardware compatible. Consulte los ejemplos y comandos en el README principal.

## Licencia

`sinapsis-framework-converter` está disponible bajo la [licencia MIT](LICENSE-MIT) o la [licencia Apache 2.0](LICENSE-APACHE).
