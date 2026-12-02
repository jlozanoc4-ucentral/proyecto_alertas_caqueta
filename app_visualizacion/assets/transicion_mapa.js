/*
 * Transición suave entre periodos en la animación del Mapa técnico.
 * Antes de cambiar de periodo, las celdas del mapa se desvanecen (el mapa base queda fijo);
 * cuando Plotly termina de dibujar el nuevo periodo, las celdas vuelven a aparecer gradualmente.
 * Se usa desde un callback de Dash del lado del navegador (window.transicionMapa).
 */
(function () {
    // Duraciones en milisegundos según el modo de la animación
    var DURACION = {
        modelo: { salida: 700, entrada: 1100 },
        historial: { salida: 220, entrada: 320 }
    };

    function graficoMapa() {
        return document.querySelector("#t-mapa .js-plotly-plot");
    }

    function capaCeldas(gd) {
        var sub = gd && gd._fullLayout && gd._fullLayout.map && gd._fullLayout.map._subplot;
        var mapa = sub && sub.map;
        if (!mapa || !gd._fullData || !gd._fullData.length) return null;
        var id = "plotly-trace-layer-" + gd._fullData[0].uid + "-fill";
        return mapa.getLayer(id) ? { mapa: mapa, id: id, opacidad: gd._fullData[0].marker.opacity } : null;
    }

    function esperar(ms) {
        return new Promise(function (resolver) { setTimeout(resolver, ms); });
    }

    // 1) Desvanecer las celdas y luego entregar el nuevo periodo al servidor
    window.transicionMapa = async function (paso, modo) {
        var gd = graficoMapa(), capa = capaCeldas(gd);
        if (!capa) return paso;  // primera carga: no hay mapa todavía
        var d = DURACION[modo] || DURACION.modelo;
        try {
            capa.mapa.setPaintProperty(capa.id, "fill-opacity-transition", { duration: d.salida, delay: 0 });
            capa.mapa.setPaintProperty(capa.id, "fill-opacity", 0);
            gd.__transicionPendiente = { opacidad: capa.opacidad, entrada: d.entrada };
        } catch (e) {
            return paso;
        }
        await esperar(d.salida);
        return paso;
    };

    // 2) Cuando Plotly dibuja el nuevo periodo, las celdas reaparecen gradualmente
    function restaurar(gd) {
        var pendiente = gd.__transicionPendiente;
        if (!pendiente) return;
        var capa = capaCeldas(gd);
        if (!capa) return;
        gd.__transicionPendiente = null;
        try {
            capa.mapa.setPaintProperty(capa.id, "fill-opacity-transition", { duration: pendiente.entrada, delay: 0 });
            capa.mapa.setPaintProperty(capa.id, "fill-opacity", pendiente.opacidad);
        } catch (e) { /* sin transición si algo falla */ }
    }

    setInterval(function () {
        var gd = graficoMapa();
        if (gd && gd.on && !gd.__escuchaTransicion) {
            gd.on("plotly_afterplot", function () { setTimeout(function () { restaurar(gd); }, 60); });
            gd.__escuchaTransicion = true;
        }
        // Respaldo: si el servidor tarda o no hubo redibujo, no dejar las celdas invisibles
        if (gd && gd.__transicionPendiente && !gd.__restauraProgramado) {
            gd.__restauraProgramado = true;
            setTimeout(function () { gd.__restauraProgramado = false; restaurar(gd); }, 4000);
        }
    }, 500);
})();
