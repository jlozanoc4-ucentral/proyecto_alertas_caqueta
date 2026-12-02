/*
 * Recuadro sombreado detrás de los nombres de los municipios.
 * Plotly no permite poner fondo al texto de un mapa, así que este script le pide directamente a
 * MapLibre (el motor del mapa) que dibuje un rectángulo redondeado oscuro detrás de cada etiqueta.
 * Busca la capa de texto de la traza llamada "Municipios" y vuelve a aplicar el estilo cada vez
 * que Plotly redibuja el mapa (por ejemplo, al cambiar un filtro).
 */
(function () {
    var NOMBRE_TRAZA = "Municipios";
    var IMAGEN = "caja-municipio";
    var COLOR_CAJA = "rgba(31, 41, 55, 0.78)";  // gris oscuro semitransparente

    function crearCaja() {
        var t = 24, r = 5, c = document.createElement("canvas");
        c.width = t; c.height = t;
        var ctx = c.getContext("2d");
        ctx.fillStyle = COLOR_CAJA;
        ctx.beginPath();
        ctx.moveTo(r, 0); ctx.lineTo(t - r, 0); ctx.quadraticCurveTo(t, 0, t, r);
        ctx.lineTo(t, t - r); ctx.quadraticCurveTo(t, t, t - r, t);
        ctx.lineTo(r, t); ctx.quadraticCurveTo(0, t, 0, t - r);
        ctx.lineTo(0, r); ctx.quadraticCurveTo(0, 0, r, 0);
        ctx.fill();
        return ctx.getImageData(0, 0, t, t);
    }

    function aplicar(gd) {
        var sub = gd._fullLayout && gd._fullLayout.map && gd._fullLayout.map._subplot;
        var mapa = sub && sub.map;
        if (!mapa || !mapa.isStyleLoaded || !gd._fullData) return;
        var traza = gd._fullData.filter(function (t) { return t.name === NOMBRE_TRAZA; })[0];
        if (!traza) return;
        var capa = "plotly-trace-layer-" + traza.uid + "-symbol";
        if (!mapa.getLayer(capa)) return;
        try {
            if (!mapa.hasImage(IMAGEN)) {
                mapa.addImage(IMAGEN, crearCaja(), {
                    pixelRatio: 2, stretchX: [[6, 18]], stretchY: [[6, 18]], content: [6, 6, 18, 18]
                });
            }
            if (mapa.getLayoutProperty(capa, "icon-image") === IMAGEN) return;  // ya aplicado
            mapa.setLayoutProperty(capa, "icon-image", IMAGEN);
            mapa.setLayoutProperty(capa, "icon-text-fit", "both");
            mapa.setLayoutProperty(capa, "icon-text-fit-padding", [2, 5, 2, 5]);
            mapa.setLayoutProperty(capa, "icon-allow-overlap", true);
            mapa.setLayoutProperty(capa, "text-allow-overlap", true);
            mapa.setPaintProperty(capa, "icon-opacity", 1);
        } catch (e) {
            if (window.console) console.warn("Etiquetas de municipios:", e);
        }
    }

    // Cruces de "ATD observada en el periodo predicho": se dibujan como texto ("+") y MapLibre oculta
    // los textos que se superponen, por eso aparecían más cruces al acercar el mapa. Aquí se le indica
    // que las muestre todas, sin importar el zoom.
    var TRAZA_CRUCES = "ATD observada en el periodo predicho";
    // [zoom, tamaño en px]: a zoom 6,6 (vista del departamento) las cruces miden ~8 px
    var TAMANO_CRUZ_POR_ZOOM = ["interpolate", ["linear"], ["zoom"], 5, 5, 6.6, 8, 8, 12, 10, 18, 13, 26];

    function mostrarTodasLasCruces(gd) {
        var sub = gd._fullLayout && gd._fullLayout.map && gd._fullLayout.map._subplot;
        var mapa = sub && sub.map;
        if (!mapa || !gd._fullData) return;
        var traza = gd._fullData.filter(function (t) { return t.name === TRAZA_CRUCES && t.mode === "text"; })[0];
        if (!traza) return;
        var capa = "plotly-trace-layer-" + traza.uid + "-symbol";
        if (!mapa.getLayer(capa)) return;
        try {
            // Plotly puede restablecer estas propiedades al redibujar; se vuelven a aplicar si cambiaron
            if (mapa.getLayoutProperty(capa, "text-allow-overlap") !== true) {
                mapa.setLayoutProperty(capa, "text-allow-overlap", true);
                mapa.setLayoutProperty(capa, "text-ignore-placement", true);
            }
            // Tamaño según el zoom: pequeñas al ver todo el departamento, más grandes al acercarse
            if (!Array.isArray(mapa.getLayoutProperty(capa, "text-size"))) {
                mapa.setLayoutProperty(capa, "text-size", TAMANO_CRUZ_POR_ZOOM);
            }
        } catch (e) {
            if (window.console) console.warn("Cruces ATD:", e);
        }
    }

    // Revisa periódicamente los mapas de la página (barato: no hace nada si ya está aplicado)
    setInterval(function () {
        var graficos = document.querySelectorAll(".js-plotly-plot");
        for (var i = 0; i < graficos.length; i++) {
            aplicar(graficos[i]);
            mostrarTodasLasCruces(graficos[i]);
        }
    }, 500);
})();
