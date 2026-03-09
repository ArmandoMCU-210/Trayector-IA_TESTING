import os
import bcrypt
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

class MongoManager:
    def __init__(self):
        self.uri = os.getenv("MONGO_URI")
        self.db_name = "agente_vocacional"
        self.collection_name = "usuarios_permitidos"
        self._client = None
        self._db = None

    @property
    def db(self):
        """Propiedad para obtener la base de datos con conexión perezosa (Lazy loading)"""
        if self._client is None:
            self._client = MongoClient(self.uri, serverSelectionTimeoutMS=5000)
            self._db = self._client[self.db_name]
        return self._db

    def verificar_usuario(self, codigo):
        """Verifica existencia y estado del test del estudiante."""
        try:
            coleccion = self.db[self.collection_name]
            usuario = coleccion.find_one({"usuario": codigo})
            
            if not usuario:
                return {"valido": False, "mensaje": "Código no encontrado."}
            
            if usuario.get("test_completado"):
                return {"valido": False, "mensaje": "Este test ya fue realizado."}
            
            return {"valido": True, "mensaje": "Acceso concedido."}
        except Exception as e:
            return {"valido": False, "mensaje": f"Error de conexión: {e}"}

    def completar_test(self, codigo):
        """Marca al estudiante como finalizado."""
        try:
            coleccion = self.db[self.collection_name]
            coleccion.update_one(
                {"usuario": codigo}, 
                {"$set": {"test_completado": True}}
            )
            return True
        except Exception as e:
            print(f"Error al actualizar: {e}")
            return False

    def guardar_resultados(self, usuario_id, top_3_carreras):
        """Guarda las 3 mejores carreras predichas para el estudiante de forma idempotente."""
        try:
            coleccion_resultados = self.db["resultados"]
            
            documento = {
                "usuario_id": usuario_id,
                "top_carreras": top_3_carreras
            }
            
            coleccion_resultados.update_one(
                {"usuario_id": usuario_id},
                {"$set": documento},
                upsert=True
            )
            return True
        except Exception as e:
            print(f"Error al guardar los resultados en la base de datos: {e}")
            return False

    def autenticar_admin(self, username, password_plano):
        """Busca al administrador y verifica su contraseña con bcrypt."""
        try:
            coleccion = self.db[self.collection_name]
            usuario_db = coleccion.find_one({"usuario": username})
            
            if not usuario_db:
                return {"valido": False, "mensaje": "Usuario no encontrado."}
            
            if "password" not in usuario_db:
                return {"valido": False, "mensaje": "Este usuario no tiene credenciales de administrador."}
            
            password_hashed = usuario_db["password"]
            
            if isinstance(password_hashed, str):
                password_hashed = password_hashed.encode('utf-8')
                
            if bcrypt.checkpw(password_plano.encode('utf-8'), password_hashed):
                return {"valido": True, "mensaje": "Acceso concedido."}
            else:
                return {"valido": False, "mensaje": "Contraseña incorrecta."}
                
        except Exception as e:
            return {"valido": False, "mensaje": f"Error de autenticación: {e}"}

    def obtener_todos_los_usuarios(self):
        """Obtiene la lista completa de usuarios y su estado, excluyendo contraseñas."""
        try:
            # Filtramos el _id y el password por seguridad y estética en la tabla
            return list(self.db[self.collection_name].find({}, {"_id": 0, "password": 0}))
        except Exception as e:
            print(f"Error al obtener usuarios: {e}")
            return []

    def obtener_todos_los_resultados(self):
        """Obtiene todos los resultados guardados."""
        try:
            return list(self.db["resultados"].find({}, {"_id": 0}))
        except Exception as e:
            print(f"Error al obtener resultados: {e}")
            return []

    def cerrar_conexion(self):
        if self._client:
            self._client.close()